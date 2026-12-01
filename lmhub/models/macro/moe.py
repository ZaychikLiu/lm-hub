"""Reference feed-forward layers and FP32, tensor-only expert routing."""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..config import LMConfig
from ..norms import RMSNorm


class ResidualShortConv1d(nn.Module):
    """Zero-initialized residual causal depthwise 1D convolution on B,T,D tensors."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        if min(dim, kernel_size) < 1:
            raise ValueError("ShortConv dimensions must be positive")
        self.dim = dim
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.zeros(dim, 1, kernel_size))
        self.weight._lmhub_role = "gate_1d"

    def forward(self, x: Tensor, active_mask: Tensor | None = None) -> Tensor:
        if active_mask is not None:
            mask = active_mask.to(x.dtype)
            while mask.ndim < x.ndim:
                mask = mask.unsqueeze(-1)
            x_in = x * mask
        else:
            mask = None
            x_in = x
        y = F.conv1d(
            F.pad(x_in.transpose(1, 2), (self.kernel_size - 1, 0)),
            self.weight.to(x.dtype),
            groups=self.dim,
        ).transpose(1, 2)
        if mask is not None:
            y = y * mask
        return x + y


class DenseFFN(nn.Module):
    def __init__(self, config: LMConfig, *, canon_d: bool = False) -> None:
        super().__init__()
        self.kind = config.ffn if config.ffn in ('relu2', 'situ_glu', 'powlu') else 'swiglu'
        self.situ_beta1 = float(getattr(config, 'situ_beta1', 4.0))
        self.situ_beta2 = float(getattr(config, 'situ_beta2', 25.0))
        self.clamp = config.swiglu_clamp
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False) if self.kind != 'relu2' else None
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.conv = nn.Conv1d(config.d_ff, config.d_ff, config.conv_kernel_size,
                              groups=config.d_ff, bias=False) if config.ffn == 'conv_swiglu' else None
        self.canon_d = ResidualShortConv1d(config.d_ff, config.conv_kernel_size) if canon_d else None
        self.mlp_out_conv = ResidualShortConv1d(config.d_model, config.conv_kernel_size) if getattr(config, 'conv_on_mlp_out', False) else None
        if self.kind == 'powlu':
            degree = int(getattr(config, 'powlu_degree', 3))
            self.powlu_coef = nn.Parameter(torch.tensor(
                [1.0 / (10.0 ** i) for i in range(degree)], dtype=torch.float32))
        else:
            self.register_parameter('powlu_coef', None)

    def _forward_from_up(self, x: Tensor, up: Tensor, active_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.canon_d is not None:
            up = self.canon_d(up, active_mask=active_mask)
        if self.w_gate is None:
            h = F.relu(up).square()
        elif self.kind == 'situ_glu':
            gate = self.w_gate(x)
            situ = (self.situ_beta1 * torch.tanh(gate / self.situ_beta1)) * torch.sigmoid(gate)
            up_cap = self.situ_beta2 * torch.tanh(up / self.situ_beta2)
            h = situ * up_cap
        elif self.kind == 'powlu':
            z = F.relu(self.w_gate(x).float()).clamp_max(8.0)
            poly = self.powlu_coef[0].float() * z
            for i in range(1, self.powlu_coef.numel()):
                poly = poly + self.powlu_coef[i].float() * z.pow(i + 1)
            h = (poly * up.float()).to(x.dtype)
        else:
            h = F.silu(self.w_gate(x)) * up
            if self.clamp > 0:
                h = h.clamp(-self.clamp, self.clamp)
        if active_mask is not None:
            mask = active_mask.to(h.dtype)
            while mask.ndim < h.ndim:
                mask = mask.unsqueeze(-1)
            h = h * mask
        else:
            mask = None
        if self.conv is not None:
            h = self.conv(F.pad(h.transpose(-1, -2), (self.conv.kernel_size[0] - 1, 0))).transpose(-1, -2)
            if mask is not None:
                h = h * mask
        out = self.w_down(h)
        if self.mlp_out_conv is not None:
            out = self.mlp_out_conv(out, active_mask=active_mask)
        return out, x.new_zeros((), dtype=torch.float32)

    def forward(self, x: Tensor, token_ids: Tensor | None = None, *, step: int = 0, active_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self._forward_from_up(x, self.w_up(x), active_mask=active_mask)


class MoEFFN(nn.Module):
    """Fine-grained MoE reference; fixed-shape masked dispatch supports FakeTensor.

    Every expert is evaluated on the token batch, with only selected expert outputs
    contributing. This deliberately favors portable autograd/shape tracing over a
    device-specific packed sparse dispatch kernel.
    """
    def __init__(self, config: LMConfig, layer_idx: int,
                 shared_experts_pool: nn.ModuleList | None = None) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError('moe_top_k must be in [1, moe_num_experts]')
        if config.moe_balance not in ('aux_loss', 'aux_free', 'quantile', 'hash', 'mqb', 'expert_choice', 'zero_expert_top_p', 'relu_routing'):
            raise ValueError(f'Unknown MoE balancing mode: {config.moe_balance}')
        config.validate()
        dim = config.moe_latent_dim if config.ffn == 'latent_moe' else config.d_model
        self.in_proj = nn.Linear(config.d_model, dim, bias=False) if dim != config.d_model else nn.Identity()
        self.out_proj = nn.Linear(dim, config.d_model, bias=False) if dim != config.d_model else nn.Identity()
        self.bottleneck_norm = RMSNorm(dim, config.norm_eps) if getattr(config, 'moe_bottleneck_norm', False) else nn.Identity()
        self.num_zero_experts = getattr(config, 'moe_num_zero_experts', 1) if config.moe_balance == 'zero_expert_top_p' else 0
        self.router = nn.Linear(config.d_model, self.num_experts + self.num_zero_experts, bias=False)
        if isinstance(self.in_proj, nn.Linear):
            self.in_proj.weight._lmhub_role_sub = 'latent_down'
            self.out_proj.weight._lmhub_role_sub = 'latent_up'
        self.router.weight._lmhub_role = 'router'
        self.router_mode = config.moe_loop_router_mode
        repeats = (config.circle_max_steps or config.loop_repeats) if config.loop_mode == 'circle' else config.loop_repeats
        self.router_steps = max(1, repeats) if config.loop_mode != 'none' else 1
        self.aux_repeats = max(1, config.loop_repeats) if config.loop_mode != 'none' else 1
        self.step_routers = nn.ModuleList(nn.Linear(config.d_model, self.num_experts + self.num_zero_experts, bias=False)
                                          for _ in range(self.router_steps - 1)) if self.router_mode == 'per_step' else nn.ModuleList()
        for router in self.step_routers:
            router.weight._lmhub_role = 'router'
        self.step_offsets = nn.Parameter(torch.zeros(self.router_steps, self.num_experts + self.num_zero_experts)) if self.router_mode == 'step_conditioned' else None
        if self.step_offsets is not None:
            self.step_offsets._lmhub_role = 'router'
        self.post_norm = RMSNorm(config.d_model, config.norm_eps) if config.moe_post_norm else nn.Identity()
        expert_config = config.with_updates(d_model=dim, d_ff=config.moe_expert_dim, ffn=config.moe_expert_ffn, conv_on_mlp_out=False)
        self.experts = shared_experts_pool if shared_experts_pool is not None else nn.ModuleList(DenseFFN(expert_config) for _ in range(self.num_experts))
        if len(self.experts) != self.num_experts:
            raise ValueError("Shared expert pool has incorrect size")
        shared_canon_d = bool(getattr(config, 'hydra_causal_capacity_moe', False) or getattr(config, 'canon_abcd', False))
        self.shared_experts = nn.ModuleList(DenseFFN(expert_config, canon_d=shared_canon_d) for _ in range(config.moe_num_shared))
        self.mlp_out_conv = ResidualShortConv1d(config.d_model, config.conv_kernel_size) if getattr(config, 'conv_on_mlp_out', False) else None
        self.shared_gate = nn.Linear(config.d_model, 1, bias=False) if config.moe_shared_gate and config.moe_num_shared else None
        if self.shared_gate is not None:
            self.shared_gate.weight._lmhub_role = 'router'
        if config.moe_balance == 'relu_routing':
            self.register_buffer('sparsity_coef', torch.tensor(config.moe_aux_loss_coef, dtype=torch.float32))
        self.register_buffer('bias', torch.zeros(self.num_experts, dtype=torch.float32))
        self.register_buffer('load_counts', torch.zeros(self.num_experts, dtype=torch.float32))
        self.register_buffer('quantile_target', torch.zeros(self.num_experts, dtype=torch.float32))
        self.register_buffer('step_bias', torch.zeros(self.router_steps - 1, self.num_experts))
        self.register_buffer('step_load_counts', torch.zeros_like(self.step_bias))
        self.register_buffer('step_quantile_target', torch.zeros_like(self.step_bias))
        self.register_buffer('quantile_calls', torch.zeros(self.router_steps))
        self._previous_assignments = None
        token = torch.arange(config.vocab_size).unsqueeze(-1)
        slots = torch.arange(self.top_k).unsqueeze(0)
        self.register_buffer('tid2eid', (token + layer_idx + slots).remainder(self.num_experts))
        self.last_telemetry: dict[str, Tensor] = {}
        self._has_load = False

    def forward(self, x: Tensor, token_ids: Tensor | None = None, *, step: int = 0, active_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        c = self.config
        flat = x.reshape(-1, x.shape[-1])
        slot = min(step, self.router_steps - 1)
        router = self.step_routers[slot - 1] if self.router_mode == 'per_step' and slot else self.router
        bias = self.bias if slot == 0 else self.step_bias[slot - 1]
        load_counts = self.load_counts if slot == 0 else self.step_load_counts[slot - 1]
        quantile_target = self.quantile_target if slot == 0 else self.step_quantile_target[slot - 1]
        active = torch.ones(flat.shape[0], 1, device=x.device) if active_mask is None else active_mask.reshape(-1, 1).float()
        denominator = active.sum().clamp_min(1)
        track_load = self.training and torch.is_grad_enabled()
        # Explicitly disable autocast: float() alone does not protect GEMM.
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(flat.float(), router.weight.float())
            if self.step_offsets is not None:
                logits = logits + self.step_offsets[slot].float()
            scores = F.relu(logits) if c.moe_balance == 'relu_routing' else (logits.softmax(-1) if c.moe_balance == 'aux_loss' else logits.sigmoid())
            selection_scores = scores + F.pad(bias.float(), (0, self.num_zero_experts))
            if c.moe_balance == 'mqb':
                # Each sequence has its own history; neither future tokens nor
                # another batch member can alter a prefix routing decision.
                sequence = scores.reshape(*x.shape[:-1], -1)
                thresholds = []
                for t in range(x.shape[-2]):
                    ordered = sequence[..., :t + 1, :].detach().sort(dim=-2).values
                    rank = t * (1 - self.top_k / self.num_experts)
                    lo = int(rank)
                    thresholds.append(ordered[..., lo, :].lerp(ordered[..., min(lo + 1, t), :], rank - lo))
                selection_scores = scores - torch.stack(thresholds, -2).reshape_as(scores)
            if c.moe_n_groups > 1:
                # Group-limited routing; arXiv:2412.19437. Stable ties favor lower indices.
                grouped = selection_scores.reshape(flat.shape[0], c.moe_n_groups, -1)
                group_scores = grouped.sort(dim=-1, descending=True, stable=True).values[..., :2].sum(-1)
                groups = group_scores.argsort(dim=-1, descending=True, stable=True)[..., :c.moe_topk_groups]
                allowed = torch.zeros_like(group_scores, dtype=torch.bool).scatter(-1, groups, True)
                allowed = allowed.unsqueeze(-1).expand_as(grouped).reshape_as(logits)
                selection_scores = selection_scores.masked_fill(~allowed, -torch.inf)
            if c.moe_balance == 'hash':
                if token_ids is None:
                    raise ValueError('Hash routing requires token_ids')
                selected = (self.tid2eid[token_ids.reshape(-1)] + step).remainder(self.num_experts)
            else:
                selected = (selection_scores.argsort(dim=-1, descending=True, stable=True)[..., :self.top_k]
                            if c.moe_n_groups > 1 else selection_scores.topk(self.top_k, dim=-1).indices)
            selected_scores = scores.gather(-1, selected)
            weights = (selected_scores if not getattr(c, 'moe_renorm', True)
                       else selected_scores / selected_scores.sum(-1, keepdim=True).clamp_min(1e-9))
            dispatch = torch.zeros_like(scores).scatter(-1, selected, weights)
            assignments = torch.zeros_like(scores).scatter(-1, selected, 1.0)
            if c.moe_balance == 'relu_routing':
                dispatch = scores
                assignments = (scores > 0).float()
            elif c.moe_balance == 'expert_choice':
                sequence = selection_scores.reshape(*x.shape[:-1], -1)
                length = x.shape[-2]
                if c.moe_expert_choice_causal:
                    chosen = []
                    for t in range(length):
                        capacity = max(1, math.ceil((t + 1) * self.top_k / self.num_experts))
                        # Current token wins ties; capacity is computed solely
                        # from the prefix length, never the eventual sequence.
                        rank = (sequence[..., :t + 1, :] > sequence[..., t:t + 1, :]).sum(-2)
                        chosen.append(rank < capacity)
                    assignments = torch.stack(chosen, -2).reshape_as(scores).float()
                else:
                    capacity = min(length, max(1, math.ceil(length * self.top_k / self.num_experts)))
                    chosen = sequence.topk(capacity, dim=-2).indices
                    assignments = torch.zeros_like(sequence).scatter(-2, chosen, 1).reshape_as(scores)
                dispatch = scores * assignments
                dispatch = dispatch / dispatch.sum(-1, keepdim=True).clamp_min(1e-9)
            elif c.moe_balance == 'zero_expert_top_p':
                probabilities = logits.softmax(-1)
                ordered, indices = probabilities.sort(-1, descending=True)
                keep = ordered.cumsum(-1) - ordered < c.moe_top_p
                assignments = torch.zeros_like(scores).scatter(-1, indices, keep.float())
                dispatch = probabilities * assignments
                dispatch = dispatch / dispatch.sum(-1, keepdim=True).clamp_min(1e-9)
            if getattr(c, 'hydra_causal_capacity_moe', False) and c.moe_balance not in ('hash', 'expert_choice', 'zero_expert_top_p', 'relu_routing'):
                seq_sel = selection_scores.reshape(*x.shape[:-1], -1)
                tok_mask = assignments.reshape(*x.shape[:-1], -1) > 0
                masked_sel = seq_sel.masked_fill(~tok_mask, -torch.inf)
                length = x.shape[-2]
                kept_steps = []
                for t_idx in range(length):
                    cap = max(1, math.ceil((t_idx + 1) * self.top_k / self.num_experts))
                    if t_idx == 0:
                        kept_steps.append(tok_mask[..., 0, :])
                    else:
                        cur = masked_sel[..., t_idx:t_idx + 1, :]
                        prev = masked_sel[..., :t_idx, :]
                        prev_mask = tok_mask[..., :t_idx, :]
                        higher_earlier = ((prev >= cur) & prev_mask).sum(dim=-2)
                        kept_steps.append(tok_mask[..., t_idx, :] & (higher_earlier < cap))
                kept = torch.stack(kept_steps, dim=-2).reshape_as(assignments)
                assignments = assignments * kept.float()
                selected_scores = scores * assignments
                dispatch = (selected_scores if not getattr(c, 'moe_renorm', True)
                            else selected_scores / selected_scores.sum(-1, keepdim=True).clamp_min(1e-9))
            assignments = assignments * active
            dispatch = dispatch * active
            self.last_dispatch = dispatch.detach()
            counts = assignments[:, :self.num_experts].sum(0)
            mean_load = counts.mean().clamp_min(1e-9)
            active_fraction = counts.sum() / (denominator * self.num_experts)
            ties = scores.sort(-1).values.diff(dim=-1) == 0
            self.last_telemetry = {
                'moe_max_vio': ((counts.max() - counts.mean()) / mean_load).detach(),
                'moe_load_cv': (counts.std(unbiased=False) / mean_load).detach(),
                'moe_dead_frac': (counts == 0).float().mean().detach(),
                'moe_tie_ratio': ((ties.float() * active).sum() / (denominator * ties.shape[-1])).detach() if self.num_experts > 1 else logits.new_zeros(()),
            }
            if c.moe_balance in ('relu_routing', 'zero_expert_top_p', 'expert_choice'):
                self.last_telemetry['moe_active_frac'] = active_fraction.detach()
            if c.moe_balance in ('relu_routing', 'zero_expert_top_p'):
                self.last_telemetry['moe_zero_token_frac'] = ((assignments[:, :self.num_experts].sum(-1) == 0).float() * active.squeeze(-1)).sum().detach() / denominator
                self.last_telemetry['moe_zero_expert_frac'] = dispatch[:, self.num_experts:].sum().detach() / denominator
            if c.loop_mode != 'none':
                probabilities = logits.softmax(-1)
                entropy = (-(probabilities * probabilities.clamp_min(1e-20).log()).sum(-1, keepdim=True) * active).sum() / denominator
                self.last_telemetry['routing_entropy'] = entropy.detach()
                if step == 0:
                    self._step_entropies = {}
                self._step_entropies = getattr(self, '_step_entropies', {})
                self._step_entropies[step] = entropy.detach()
                self.last_telemetry['routing_entropy_by_step'] = dict(self._step_entropies)
                chosen = assignments.detach() > 0
                previous = self._previous_assignments
                if step > 0 and previous is not None and previous.shape == chosen.shape:
                    intersection = (chosen & previous).sum(-1).float()
                    union = (chosen | previous).sum(-1).clamp_min(1)
                    self.last_telemetry['cross_loop_jaccard'] = ((intersection / union) * active.squeeze(-1)).sum() / denominator
                else:
                    self.last_telemetry['cross_loop_jaccard'] = logits.new_zeros(())
                self._previous_assignments = chosen
            aux = logits.new_zeros(())
            if c.moe_balance == 'relu_routing':
                # Adaptive L1 penalty on unnormalized ReLU gates; arXiv:2412.14711.
                aux = self.sparsity_coef.detach().clone() * (scores * active).sum() / denominator
                if track_load:
                    with torch.no_grad():
                        direction = (active_fraction.detach() - self.top_k / self.num_experts).sign()
                        self.sparsity_coef.mul_(torch.exp(c.moe_bias_lr * direction * (active.sum() > 0))).clamp_(1e-8, 1e3)
                self.last_telemetry['moe_sparsity_coef'] = self.sparsity_coef.detach().clone()
            if c.moe_balance == 'aux_loss':
                load_fraction = assignments.sum(0) / (denominator * self.top_k)
                aux = c.moe_aux_loss_coef * self.num_experts * ((scores * active).sum(0) / denominator * load_fraction).sum()
                aux = aux + c.moe_z_loss_coef * (logits.logsumexp(-1).square() * active.squeeze(-1)).sum() / denominator
            if track_load and c.moe_balance in ('aux_free', 'quantile'):
                with torch.no_grad():
                    load_counts.add_(counts.detach())
                    if c.moe_balance == 'quantile':
                        # The negative per-expert upper-quantile threshold aligns
                        # all experts at zero; additive common offsets cancel.
                        # Inactive rows sort after all participating tokens.
                        ordered = scores.detach().masked_fill(active == 0, torch.inf).sort(dim=0).values
                        rank = (active.sum() - 1).clamp_min(0) * (1.0 - self.top_k / self.num_experts)
                        lower = rank.long().clamp(max=scores.shape[0] - 1)
                        upper = (lower + 1).clamp(max=scores.shape[0] - 1)
                        low = ordered.gather(0, lower.expand(1, ordered.shape[-1])).squeeze(0)
                        high = ordered.gather(0, upper.expand(1, ordered.shape[-1])).squeeze(0)
                        high = torch.where(torch.isfinite(high), high, low)
                        threshold = low.lerp(high, rank - lower)
                        threshold = torch.where(active.sum() > 0, threshold, torch.zeros_like(threshold))
                        quantile_target.add_(-threshold + threshold.mean())
                        self.quantile_calls[slot].add_((active.sum() > 0).float())
                    self._has_load = True
        latent = self.in_proj(flat)
        combined = torch.zeros_like(latent)
        for index, expert in enumerate(self.experts):
            expert_out, _ = expert(latent.reshape(*x.shape[:-1], -1), active_mask=active_mask)
            expert_out = expert_out.reshape_as(latent)
            combined = combined + expert_out * dispatch[:, index:index + 1].to(expert_out.dtype)
        if self.num_zero_experts:
            combined = combined + latent * dispatch[:, self.num_experts:].sum(-1, keepdim=True).to(latent.dtype)
        combined = combined * c.moe_routed_scaling_factor
        for expert in self.shared_experts:
            shared, _ = expert(latent.reshape(*x.shape[:-1], -1), active_mask=active_mask)
            shared = shared.reshape_as(latent)
            if self.shared_gate is not None:
                shared = shared * self.shared_gate(flat).sigmoid().to(shared.dtype)
            combined = combined + shared
        out = self.post_norm(self.out_proj(self.bottleneck_norm(combined)).reshape_as(x))
        if self.mlp_out_conv is not None:
            out = self.mlp_out_conv(out, active_mask=active_mask)
        return out, aux / self.aux_repeats

    @torch.no_grad()
    def update_load_balance_bias(self) -> None:
        if not self._has_load:
            return
        for slot in range(self.router_steps):
            bias = self.bias if slot == 0 else self.step_bias[slot - 1]
            counts = self.load_counts if slot == 0 else self.step_load_counts[slot - 1]
            target = self.quantile_target if slot == 0 else self.step_quantile_target[slot - 1]
            if self.config.moe_balance == 'aux_free':
                direction = (counts.float() - counts.float().mean()).sign()
                bias.sub_((self.config.moe_bias_lr * (direction - direction.mean())).to(bias.dtype))
            elif self.config.moe_balance == 'quantile':
                rate = min(max(self.config.moe_bias_lr, 0.0), 1.0)
                updated = target / self.quantile_calls[slot].clamp_min(1)
                bias.lerp_(updated.to(bias.dtype), rate * (self.quantile_calls[slot] > 0))
            counts.zero_()
            target.zero_()
        self.quantile_calls.zero_()
        self._has_load = False


class LatentMoE(MoEFFN):
    """MoE with tagged down/up latent projections."""


def build_ffn(config: LMConfig, layer_idx: int,
              shared_experts_pool: nn.ModuleList | None = None) -> nn.Module:
    if config.ffn in ('swiglu', 'relu2', 'conv_swiglu', 'situ_glu', 'powlu') or layer_idx < config.moe_dense_prefix_layers:
        return DenseFFN(config)
    cls = LatentMoE if config.ffn == 'latent_moe' else MoEFFN
    return cls(config, layer_idx, shared_experts_pool)
