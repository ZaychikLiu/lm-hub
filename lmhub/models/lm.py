"""Composable language model with residual, recurrent-depth and memory routing."""
from __future__ import annotations

from typing import Any
import inspect
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..losses import apply_softcap, compute_lm_loss, output_z_loss
from .config import LMConfig
from .norms import build_norm
from .mixers.attention import _kv_share_producer_idx
from .mixers.hybrid import build_mixer
from .macro.residual import (HyperConnectionRouter, HyperConnectionReadMerge, AttnResAggregator,
                             DepthResidualAggregator, ResidualUpdate, HC_MODES, DEPTH_MODES)
from .macro.moe import build_ffn, DenseFFN, MoEFFN, ResidualShortConv1d
from .macro.memory import (EngramMemory, MemoryAttentionValueAug, XGramMemory,
                           ProductKeyMemory, PLEStemMemory, CartridgePrefix, OverEmbeddingMemory,
                           HashedNgramMemory)
from .mixers.modifiers import CanonABCD, CopyPasteLMHead
from .macro.looped import LoopController


class RankGatedNorm(nn.Module):
    """Low-rank GatedNorm: y = x * sigmoid(silu(x W_down) W_up)."""

    def __init__(self, dim: int, rank: int = 64) -> None:
        super().__init__()
        eff_rank = max(1, min(rank, max(8, dim // 4), dim)) if dim >= 2 else 1
        self.w_down = nn.Linear(dim, eff_rank, bias=False)
        self.w_up = nn.Linear(eff_rank, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(self.w_up(F.silu(self.w_down(x))))


def _build_norm(config: LMConfig, dim: int) -> nn.Module:
    if config.norm == "gatednorm":
        return RankGatedNorm(dim, rank=getattr(config, "gated_norm_rank", 64))
    return build_norm(config.norm, dim, config.norm_eps)


def _is_fake(x: Tensor) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor
    return isinstance(x, FakeTensor) or x.device.type == "meta"


class _Sparse24(nn.Module):
    def forward(self, weight: Tensor) -> Tensor:
        width = weight.shape[-1]
        padded = F.pad(weight, (0, (-width) % 4)).reshape(weight.shape[0], -1, 4)
        chosen = padded.detach().abs().topk(2, dim=-1).indices
        mask = torch.zeros_like(padded).scatter(-1, chosen, 1)
        sparse = (padded * mask).reshape(weight.shape[0], -1)[:, :width]
        return weight + (sparse - weight).detach()


class _BitNet158Weight(nn.Module):
    def forward(self, weight: Tensor) -> Tensor:
        if _is_fake(weight):
            return weight
        scale = weight.float().abs().mean().clamp_min(1e-5)
        w_q = ((weight.float() / scale).round().clamp(-1.0, 1.0) * scale).to(weight.dtype)
        return weight + (w_q - weight).detach()


class ModularBlock(nn.Module):
    """Two sublayers with independently parameterized residual routing."""

    def __init__(self, config: LMConfig, layer_idx: int, mixer_type: str, pe_type: str, shared_experts_pool: nn.ModuleList | None = None):
        super().__init__()
        self.config, self.layer_idx, self.mixer_type = config, layer_idx, mixer_type
        self.mixer = build_mixer(config, layer_idx, mixer_type, pe_type)
        self.ffn = build_ffn(config, layer_idx, shared_experts_pool)
        self.norm1 = _build_norm(config, config.d_model)
        self.norm2 = _build_norm(config, config.d_model)
        self.post1 = _build_norm(config, config.d_model) if config.residual == "perinorm" else nn.Identity()
        self.post2 = _build_norm(config, config.d_model) if config.residual == "perinorm" else nn.Identity()
        self.dropout = nn.Dropout(config.dropout)
        self.carving_weights = nn.Parameter(torch.full((2,), 0.95)) if config.carving_gates else None
        self.alpha = (2 * config.n_layers) ** 0.25 if config.residual == "deepnorm" else 1.0
        self.hc = config.residual in HC_MODES
        self.attnres = config.residual in DEPTH_MODES
        update_config = config
        if config.residual == "unet_skip" and layer_idx < (config.n_layers + 1) // 2:
            update_config = config.with_updates(residual="prenorm")
        self.residual_update = ResidualUpdate(update_config) if not (self.hc or self.attnres) else None
        self.canon = nn.ModuleList(CanonABCD(config.d_model, config.conv_kernel_size) for _ in range(4)) if config.canon_abcd else None
        self.canon_writes = nn.ModuleList(ResidualShortConv1d(config.d_model, config.conv_kernel_size) for _ in range(2)) if getattr(config, "canon_write", False) else None
        self.x0_lambdas = nn.Parameter(torch.zeros(2)) if config.use_resid_x0_lambdas else None
        if getattr(config, "use_layer_scalar", False):
            self.layer_scalar = nn.Parameter(torch.ones(()))
            self.layer_scalar._lmhub_role = "gate_1d"
        else:
            self.register_parameter("layer_scalar", None)
        sig_params = inspect.signature(self.mixer.forward).parameters
        self.mixer_keywords = frozenset(sig_params)
        self.mixer_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        if self.hc:
            self.routes = nn.ModuleList([
                HyperConnectionRouter(config.d_model, config.hc_streams,
                                      config.residual, config.mhc_sinkhorn_iters, active_streams=config.xhc_active_streams)
                for _ in range(2)
            ])
        if self.hc and config.residual == "simple_hc":
            self.routes[1] = self.routes[0]
        if self.attnres:
            plan = LoopController.plan(config)
            depth = len(plan)
            separate_sublayers = config.attnres_separate_sublayers and (getattr(config, "attnres_granularity", "sublayer") == "sublayer")
            extra_depth_sources = 1 if (getattr(config, "use_ngram_memory", False) and getattr(config, "ngram_inject", "embed") == "source") else 0
            sublayer_sources = 2 * depth if separate_sublayers else depth
            size = max(1, (sublayer_sources + config.attnres_blocks - 1)
                       // config.attnres_blocks) if config.residual == "block_attnres" else None
            max_sources = 1 + extra_depth_sources + 2 * depth
            def pair():
                modules = nn.ModuleList(DepthResidualAggregator(config, max_sources, size)
                                        for _ in range(2))
                for module in modules:
                    if config.residual in ("mhar", "lr_attnres", "moda", "whitematter", "mudd"):
                        module.register_parameter("query", None)
                    if config.residual in ("mhar", "lr_attnres", "moda", "msar", "whitematter", "mudd"):
                        module.register_parameter("previous_bias", None)
                if not separate_sublayers:
                    modules[1] = modules[0]
                return modules
            if config.loop_untie_attnres_queries:
                executed_steps = sorted({step for layer, step in plan if layer == layer_idx})
                self.loop_step_indices = {step: index for index, step in enumerate(executed_steps)}
                self.loop_aggregators = nn.ModuleList(pair() for _ in executed_steps)
            else:
                self.aggregators = pair()

    def forward(self, x: Tensor, *, token_ids: Tensor | None = None,
                shared_kv: Any = None, v0: Tensor | None = None,
                v_aug: Tensor | None = None, exec_mode: str | None = None,
                sources: list[Tensor] | None = None,
                extra_sources: list[Tensor] | None = None,
                residual_scale: float = 1.0, step: int = 0,
                embedded: Tensor | None = None, bridge: Tensor | None = None,
                shared_indexer_logits: Tensor | None = None,
                mirror_h: Tensor | None = None, active_mask: Tensor | None = None,
                loop_repeats: int | None = None) -> tuple[Tensor, Tensor, dict[str, Any]]:
        if v_aug is not None and v_aug.ndim == 3:
            b, t, _ = v_aug.shape
            v_aug = v_aug.reshape(b, t, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
            v_aug = v_aug.repeat_interleave(self.config.n_heads // self.config.n_kv_heads, dim=1)
        aux = x.new_zeros((), dtype=torch.float32)
        if self.carving_weights is not None:
            aux = aux + self.config.carving_l1_coef * self.carving_weights.clamp(0.0, 1.0).mean()
        extras: dict[str, Any] = {}
        active_bool = None
        if active_mask is not None:
            ab = active_mask.bool()
            if ab.ndim == 3 and ab.shape[-1] == 1:
                ab = ab.squeeze(-1)
            active_bool = ab.unsqueeze(-1)
        active_hc = active_bool.unsqueeze(-2) if (active_bool is not None and self.hc) else active_bool
        gate_src = x.mean(dim=-2) if self.hc else x
        for idx, norm in enumerate((self.norm1, self.norm2)):
            before_sub = x
            ctx = None
            if self.hc:
                branch, ctx = self.routes[idx].read(x, gate_src=gate_src if self.config.residual == "simple_hc" else None)
            elif self.attnres:
                if sources is None:
                    raise ValueError("Attention residuals require a shared depth-source list")
                agg = (self.loop_aggregators[self.loop_step_indices[step]] if hasattr(self, "loop_aggregators") else self.aggregators)[idx]
                branch = agg(sources, extra_sources=extra_sources)
            else:
                branch = x
            residual_input = branch
            if self.canon is not None:
                if active_bool is not None:
                    canon_in = branch * active_bool.to(branch.dtype)
                    branch = torch.where(active_bool, self.canon[2 * idx](canon_in), branch)
                else:
                    branch = self.canon[2 * idx](branch)
            if self.config.residual not in ("postnorm", "deepnorm"):
                if active_bool is not None and isinstance(norm, nn.Sequential):
                    for sub_op in norm:
                        if hasattr(sub_op, "size") or isinstance(sub_op, nn.Conv1d):
                            branch = torch.where(active_bool, sub_op(branch * active_bool.to(branch.dtype)), branch)
                        else:
                            branch = sub_op(branch)
                else:
                    branch = norm(branch)
            if idx == 0:
                kwargs = dict(shared_kv=shared_kv, v0=v0, v_aug=v_aug, exec_mode=exec_mode,
                              token_ids=token_ids, shared_indexer_logits=shared_indexer_logits,
                              mirror_h=mirror_h)
                out, loss, extras = self.mixer(branch, **{k: v for k, v in kwargs.items()
                    if self.mixer_var_kwargs or k in self.mixer_keywords})
            else:
                if isinstance(self.ffn, MoEFFN):
                    out, loss = self.ffn(branch, token_ids=token_ids, step=step, active_mask=active_mask)
                    if self.config.loop_mode == "circle" and loop_repeats is not None and loop_repeats > 0:
                        loss = loss * (self.ffn.aux_repeats / loop_repeats)
                else:
                    ffn_sig = inspect.signature(self.ffn.forward).parameters
                    if "active_mask" in ffn_sig:
                        out, loss = self.ffn(branch, token_ids=token_ids, active_mask=active_mask)
                    else:
                        out, loss = self.ffn(branch, token_ids=token_ids)
            aux = aux + loss
            if active_bool is not None:
                out = out * active_bool.to(out.dtype)
            if self.canon is not None:
                out = self.canon[2 * idx + 1](out)
                if active_bool is not None:
                    out = out * active_bool.to(out.dtype)
            if self.canon_writes is not None:
                out = self.canon_writes[idx](out, active_mask=active_mask)
            if self.x0_lambdas is not None and embedded is not None:
                out = out + self.x0_lambdas[idx].to(out.dtype) * embedded
            if self.config.residual == "perinorm":
                out = (self.post1 if idx == 0 else self.post2)(out)
            if self.carving_weights is not None:
                out = out * self.carving_weights[idx].clamp(0.0, 1.0)
            out = self.dropout(out) * residual_scale
            if active_bool is not None:
                out = out * active_bool.to(out.dtype)
            if self.hc:
                x = self.routes[idx].write(x, out, ctx)
            elif self.attnres:
                masked_out = out if active_bool is None else out * active_bool.to(out.dtype)
                x = residual_input + masked_out
                sources.append(x if self.config.residual in ("denseformer", "mudd") else masked_out)
            else:
                x = self.residual_update(self.alpha * x, out, bridge=bridge)
                if self.config.residual in ("postnorm", "deepnorm"):
                    x = norm(x)
            if active_hc is not None:
                x = torch.where(active_hc, x, before_sub)
        if self.layer_scalar is not None:
            scalar_x = x * self.layer_scalar.to(x.dtype)
            x = torch.where(active_hc, scalar_x, x) if active_hc is not None else scalar_x
        return x, aux, extras


class _SequentialMTPStage(nn.Module):
    """Single DeepSeek-V3 style sequential MTP block."""

    def __init__(self, config: LMConfig):
        super().__init__()
        self.hidden_norm = build_norm("rmsnorm", config.d_model, config.norm_eps)
        self.embed_norm = build_norm("rmsnorm", config.d_model, config.norm_eps)
        self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.ffn_norm = build_norm("rmsnorm", config.d_model, config.norm_eps)
        self.ffn = DenseFFN(config.with_updates(ffn="swiglu"))

    def forward(self, hidden: Tensor, token_embeds: Tensor) -> Tensor:
        combined = torch.cat((self.hidden_norm(hidden), self.embed_norm(token_embeds)), dim=-1)
        h = self.proj(combined)
        ffn_out, _ = self.ffn(self.ffn_norm(h))
        return h + ffn_out


class SequentialMTPModule(nn.Module):
    """Chained DeepSeek-V3 Multi-Token Prediction stages sharing token_embedding & lm_head."""

    def __init__(self, config: LMConfig):
        super().__init__()
        self.config = config
        self.stages = nn.ModuleList(
            _SequentialMTPStage(config) for _ in range(int(config.use_mtp_heads))
        )

    def forward(
        self,
        hidden: Tensor,
        targets: Tensor,
        token_embedding: nn.Embedding,
        final_norm: nn.Module,
        lm_head: nn.Linear,
    ) -> list[Tensor]:
        losses: list[Tensor] = []
        h = hidden
        seq_len = targets.shape[1]
        for offset, stage in enumerate(self.stages, 1):
            if offset >= seq_len:
                break
            step_tokens = targets[:, offset - 1 : seq_len - 1]
            valid_tok = step_tokens.ne(-100)
            safe_tok = torch.where(valid_tok, step_tokens, 0)
            tok_emb = token_embedding(safe_tok).to(h.dtype) * valid_tok.unsqueeze(-1).to(h.dtype)
            h = stage(h[:, :-1], tok_emb)
            future = targets[:, offset:]
            logits = apply_softcap(
                lm_head(final_norm(h)),
                self.config.logit_softcap,
                self.config.softcap_mode,
            ).float()
            loss = compute_lm_loss(
                logits.reshape(-1, self.config.vocab_size),
                future.reshape(-1),
                mode=self.config.lm_loss_mode,
                alpha=self.config.lm_loss_alpha,
                reduction="sum",
            ) / future.ne(-100).sum().clamp_min(1)
            losses.append(loss)
        return losses


class ModularLM(nn.Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        memory_types = {"engram": EngramMemory, "xgram": XGramMemory, "pkm": ProductKeyMemory,
                        "ple_stem": PLEStemMemory, "cartridge": CartridgePrefix, "oe": OverEmbeddingMemory}
        self.memory = memory_types[config.memory_aug](config) if config.memory_aug in memory_types else None
        if isinstance(self.memory, ProductKeyMemory):
            # Hidden-state lookup uses the model embedding, not a second token stem.
            self.memory.token_stem = None
        self.value_memory = MemoryAttentionValueAug(config) if config.memory_aug == "memory_attn" else None
        self.ngram_memory = HashedNgramMemory(config) if getattr(config, "use_ngram_memory", False) else None
        self.canon_embed = ResidualShortConv1d(config.d_model, config.conv_kernel_size) if getattr(config, "canon_embed", False) else None
        self.canon_readout = ResidualShortConv1d(config.d_model, config.conv_kernel_size) if getattr(config, "canon_readout", False) else None
        self.ihc_final_merge = HyperConnectionReadMerge(config.d_model, config.hc_streams) if config.residual == "ihc" else None
        self.blocks = nn.ModuleList()
        shared_pool = None
        block_config = config.with_updates(ffn="moe") if config.loop_mode == "foil" and config.ffn not in ("moe", "latent_moe") else config
        for i, (mixer, pe) in enumerate(zip(config.resolved_layer_mixers(), config.resolved_layer_pes())):
            block = ModularBlock(block_config, i, mixer, pe, shared_pool)
            self.blocks.append(block)
            if config.moe_shared_pool and isinstance(block.ffn, MoEFFN):
                shared_pool = block.ffn.experts
        if config.loop_mode == "foil":
            shared = next(b.ffn for b in self.blocks if isinstance(b.ffn, MoEFFN))
            for block in self.blocks:
                if isinstance(block.ffn, MoEFFN):
                    block.ffn = shared
        if config.residual == "simple_hc":
            for i, block in enumerate(self.blocks):
                block.routes = self.blocks[i - i % config.simplehc_group].routes
        self.hnet_gate = nn.Linear(config.d_model, 1) if config.use_hnet_chunk and config.n_layers >= 3 else None
        if self.hnet_gate is not None:
            for parameter in self.hnet_gate.parameters():
                parameter._lmhub_role = "router"
        self.loop = LoopController(config)
        self.final_norm = _build_norm(config, config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        nn.init.normal_(self.token_embedding.weight, std=config.init_std)
        if config.tie_embeddings and not config.mup_enabled:
            self.lm_head.weight = self.token_embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.init_std)
        already_inited_embeddings = {id(self.token_embedding.weight)}
        if self.loop.step_embeddings is not None:
            already_inited_embeddings.add(id(self.loop.step_embeddings.weight))
        if self.loop.iter_adaln is not None:
            already_inited_embeddings.add(id(self.loop.iter_adaln.weight))
        if self.ngram_memory is not None:
            already_inited_embeddings.update(id(t.weight) for t in self.ngram_memory.tables)
        for mod_name, module in self.named_modules():
            if isinstance(module, nn.Embedding) and id(module.weight) not in already_inited_embeddings:
                if not mod_name.endswith(".value_embed") and not _is_fake(module.weight) and torch.count_nonzero(module.weight) != 0:
                    nn.init.normal_(module.weight, mean=0.0, std=config.init_std)

        self.copy_head = CopyPasteLMHead(config.d_model, config.vocab_size) if config.use_cplm_head else None
        if self.copy_head is not None:
            self.copy_head.lm_head = self.lm_head
        n_mtp = int(config.use_mtp_heads)
        if n_mtp > 0 and getattr(config, "mtp_mode", "parallel_linear") == "sequential_block":
            self.mtp_heads = nn.ModuleList()
            self.mtp_module = SequentialMTPModule(config)
        else:
            self.mtp_heads = nn.ModuleList(
                nn.Linear(config.d_model, config.vocab_size, bias=False)
                for _ in range(n_mtp)
            )
            self.mtp_module = None
        self.smear_gate = nn.Parameter(torch.zeros(config.d_model)) if config.use_smear else None
        self.backout = nn.Parameter(torch.zeros(config.d_model)) if config.use_backout else None
        self.sps_token = nn.Parameter(torch.zeros(config.d_model)) if config.use_sps_stream else None
        if config.mup_enabled:
            roles = self.parameter_groups_by_role()
            with torch.no_grad():
                for p in roles["embedding"]:
                    nn.init.normal_(p, std=0.25)
                for p in roles["matrix_muon"]:
                    if p.ndim == 2:
                        nn.init.normal_(p, std=p.shape[1] ** -0.5)
                for p in roles["lm_head"]:
                    nn.init.normal_(p, std=math.sqrt(config.mup_base_width) / config.d_model)
        if config.zero_init_residual:
            for block in self.blocks:
                for name, module in block.named_modules():
                    if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in ("out_proj", "o_proj", "w_down", "down_proj"):
                        nn.init.zeros_(module.weight)
        use_sparse_2_4 = bool(config.weight_sparsity_2_4)
        use_bitnet = bool(getattr(config, "bitnet_ternary", False))
        if use_sparse_2_4 or use_bitnet:
            from torch.nn.utils import parametrize
            matrix_ids = {id(p) for p in self.parameter_groups_by_role()["matrix_muon"]}
            target_linears = [
                module for module in self.modules()
                if isinstance(module, nn.Linear) and id(module.weight) in matrix_ids
            ]
            for module in target_linears:
                if use_sparse_2_4:
                    parametrize.register_parametrization(module, "weight", _Sparse24())
                if use_bitnet:
                    parametrize.register_parametrization(module, "weight", _BitNet158Weight())

    def set_step(self, step: int) -> None:
        for module in self.modules():
            if module is not self and callable(getattr(module, "set_step", None)):
                module.set_step(step)

    def _stack(self, embedded: Tensor, ids: Tensor, v_aug: Tensor | None,
               exec_mode: str | None, collect: bool, single_pass: bool = False,
               layer_indices: range | None = None,
               initial_bridges: dict[int, Tensor] | None = None,
               apply_backout: bool = True,
               extra_sources: list[Tensor] | None = None) -> dict[str, Any]:
        x = embedded
        hc = self.config.residual in HC_MODES
        if hc:
            x = x.unsqueeze(-2).expand(*x.shape[:-1], self.config.hc_streams, x.shape[-1])
        sources = [embedded]
        aux = embedded.new_zeros((), dtype=torch.float32)
        shared_kv = v0 = None
        producer_kv: dict[int, Any] = {}
        index_cache = mirror_h = None
        layer_bridges: dict[int, Tensor] = dict(initial_bridges or {})
        loop_kv: dict[int, Any] = {}
        midpoint = None
        prediction = embedded + self.sps_token if self.sps_token is not None else None
        if prediction is not None and hc:
            prediction = prediction.unsqueeze(-2).expand_as(x)
        prediction_sources = [embedded + self.sps_token if self.sps_token is not None else embedded]
        cumulative = None
        pred_cumulative = None
        step_start = x
        pred_step_start = prediction
        states: list[Tensor] = []
        rms: list[float] = []
        telemetry: dict[str, Any] = {}
        exits: list[Tensor] = []
        halts: list[Tensor] = []
        previous_step = -1
        active = torch.ones_like(ids, dtype=embedded.dtype).unsqueeze(-1)
        prelude_out = embedded
        prediction_prelude = prediction
        truncated_steps: set[int] = set()
        plan = [(i, 0) for i in range(len(self.blocks))] if single_pass else self.loop.execution_plan()
        if layer_indices is not None:
            plan = [(i, 0) for i in layer_indices]
        total_steps = max(step for _, step in plan) + 1
        truncate = self.config.loop_truncate_bptt
        step_order: dict[int, list[int]] = {}
        for l_idx, s_idx in plan:
            step_order.setdefault(s_idx, []).append(l_idx)
        resolved_mixers = self.config.resolved_layer_mixers()
        first_dsa = resolved_mixers.index("dsa") if "dsa" in resolved_mixers else -1
        for pos, (layer_idx, step) in enumerate(plan):
            block = self.blocks[layer_idx]
            if step != previous_step:
                if cumulative is not None and "recurrence" in cumulative:
                    recurrence = cumulative["recurrence"]
                    x = x + (recurrence - x.mean(-2)).unsqueeze(-2) if hc else recurrence
                if pred_cumulative is not None and "recurrence" in pred_cumulative and prediction is not None:
                    pred_rec = pred_cumulative["recurrence"]
                    prediction = prediction + (pred_rec - prediction.mean(-2)).unsqueeze(-2) if hc else pred_rec
                huginn_boundary = (self.config.loop_mode == "huginn" and self.training
                    and self.loop.repeats > self.config.huginn_backprop_loops
                    and step > 0 and step == self.loop.repeats - self.config.huginn_backprop_loops)
                if step not in truncated_steps and ((0 < truncate < total_steps and step == total_steps - truncate) or huginn_boundary):
                    truncated_steps.add(step)
                    x = x.detach()
                    sources = [source.detach() for source in sources]
                    if extra_sources is not None:
                        extra_sources = [source.detach() for source in extra_sources]
                    prediction_sources = [source.detach() for source in prediction_sources]
                    prediction = prediction.detach() if prediction is not None else None
                    aux = aux.detach()
                    def detach(value):
                        if isinstance(value, Tensor):
                            return value.detach()
                        if isinstance(value, dict):
                            return {k: detach(v) for k, v in value.items()}
                        if isinstance(value, (tuple, list)):
                            return type(value)(detach(v) for v in value)
                        return value
                    loop_kv, shared_kv, v0 = detach(loop_kv), detach(shared_kv), detach(v0)
                    producer_kv = detach(producer_kv)
                    index_cache, layer_bridges = detach(index_cache), detach(layer_bridges)
                    mirror_h, midpoint, cumulative = detach(mirror_h), detach(midpoint), detach(cumulative)
                    pred_cumulative = detach(pred_cumulative)
                    active = active.detach()
                step_start = x
                pred_step_start = prediction
                flat = x.mean(-2) if hc else x
                loop_input = self.loop.reembed(flat, self.token_embedding.weight) if self.config.loop_mode == "discoloop" and step > 0 else flat
                injection = prelude_out if self.config.loop_mode in ("prc", "fixed_recursive") else embedded
                stepped = self.loop.step_input(loop_input, injection, step)
                delta = stepped - flat
                if self.config.loop_mode == "mor":
                    delta = delta * active
                if self.config.loop_mode == "huginn" and cumulative is not None and "steps" in cumulative:
                    delta = delta * (step < cumulative["steps"])
                x = x + delta.unsqueeze(-2) if hc else x + delta
                if block.attnres:
                    if self.config.residual == "denseformer":
                        sources = [*sources[:-1], sources[-1] + delta]
                    else:
                        sources = [source + delta for source in sources]
                if prediction is not None:
                    pred_flat = prediction.mean(-2) if hc else prediction
                    pred_input = self.loop.reembed(pred_flat, self.token_embedding.weight) if self.config.loop_mode == "discoloop" and step > 0 else pred_flat
                    pred_injection = (prediction_prelude.mean(-2) if hc else prediction_prelude) if self.config.loop_mode in ("prc", "fixed_recursive") else embedded
                    pred_delta = self.loop.step_input(pred_input, pred_injection, step) - pred_flat
                    if self.config.loop_mode == "mor":
                        pred_delta = pred_delta * active
                    if self.config.loop_mode == "huginn" and cumulative is not None and "steps" in cumulative:
                        pred_delta = pred_delta * (step < cumulative["steps"])
                    prediction = prediction + (pred_delta.unsqueeze(-2) if hc else pred_delta)
                    if block.attnres:
                        prediction_sources = [source + pred_delta for source in prediction_sources]
                if self.config.loop_mode != "none" and self.config.loop_mode != "aabbcc":
                    if (not self.config.loop_share_global_kv) and not (
                        block.mixer_type in ("yoco", "yoco_pp") and layer_idx >= max(1, self.config.n_layers // 2)):
                        shared_kv = None
                    if not (self.config.loop_mode == "plt" or self.config.loop_share_global_kv):
                        loop_kv.clear()
                        layers_in_step = step_order.get(step, ())
                        first_pos_in_step = {l: idx for idx, l in enumerate(layers_in_step)}
                        for l_cur in layers_in_step:
                            p_idx = _kv_share_producer_idx(self.config, l_cur)
                            if p_idx is not None and p_idx in first_pos_in_step and first_pos_in_step[p_idx] < first_pos_in_step[l_cur]:
                                producer_kv.pop(p_idx, None)
                        if first_dsa >= 0 and first_dsa in first_pos_in_step and first_pos_in_step[first_dsa] == 0:
                            index_cache = None
                        elif first_dsa >= 0 and self.config.loop_mode == "circle":
                            index_cache = None
                previous_step = step
            cross = block.mixer_type in ("yoco", "yoco_pp") and layer_idx >= self.config.n_layers // 2
            active_mask = active.squeeze(-1) if self.config.loop_mode == "mor" else None
            if self.config.loop_mode == "huginn" and cumulative is not None and "steps" in cumulative:
                active_mask = (step < cumulative["steps"]).squeeze(-1).expand_as(ids)
            before_block = x
            before_prediction = prediction
            if isinstance(self.memory, PLEStemMemory):
                addition = self.memory(ids, x.mean(-2) if hc else x, layer_idx=layer_idx)
                if active_mask is not None:
                    addition = addition * active_mask.unsqueeze(-1)
                x = x + (addition.unsqueeze(-2) if hc else addition)
                if block.attnres:
                    if self.config.residual == "denseformer":
                        sources = [*sources[:-1], sources[-1] + addition]
                    else:
                        sources = [source + addition for source in sources]
                if prediction is not None:
                    pred_addition = self.memory(ids, prediction.mean(-2) if hc else prediction, layer_idx=layer_idx)
                    if active_mask is not None:
                        pred_addition = pred_addition * active_mask.unsqueeze(-1)
                    prediction = prediction + (pred_addition.unsqueeze(-2) if hc else pred_addition)
                    if block.attnres:
                        prediction_sources = [source + pred_addition for source in prediction_sources]
            uses_mirror = getattr(block.mixer, "uses_kv_mirror", block.mixer_type == "kv_mirror")
            cache = shared_kv if cross or block.mixer_type == "hysparse2" else None
            if (self.config.loop_mode == "plt" or self.config.loop_share_global_kv) and step > 0 and block.mixer_type not in ("swa", "chunk_attn", "yoco", "yoco_pp"):
                cache = loop_kv.get(layer_idx, cache)
            if uses_mirror and mirror_h is not None:
                cache = {"kv_mirror_h": mirror_h}
            producer_idx = _kv_share_producer_idx(self.config, layer_idx)
            if cache is None and getattr(block.mixer, "is_shared_kv_consumer", False) and producer_idx is not None:
                cache = producer_kv.get(producer_idx)
            bridge = layer_bridges.get(self.config.n_layers - 1 - layer_idx)
            dsa_logits = (index_cache if (block.mixer_type == "dsa"
                                          and (getattr(block.mixer, "is_shared_indexer_consumer", False)
                                               or (self.config.dsa_share_indexer and index_cache is not None)))
                          else None)
            x, loss, extra = block(x, token_ids=ids, shared_kv=cache,
                                  v0=v0, v_aug=v_aug, exec_mode=exec_mode, step=step,
                                  embedded=embedded, bridge=bridge, shared_indexer_logits=dsa_logits,
                                  mirror_h=mirror_h, sources=sources, extra_sources=extra_sources,
                                  residual_scale=self.loop.residual_scale,
                                  active_mask=active_mask, loop_repeats=self.loop.repeats)
            if step == 0 and layer_idx == self.config.loop_prelude_layers - 1:
                prelude_out = x.mean(-2) if hc else x
            if layer_idx < self.config.n_layers // 2:
                layer_bridges[layer_idx] = x
            if layer_idx == self.config.n_layers // 2:
                midpoint = x.mean(-2) if hc else x
            if self.config.dsa_share_indexer and "shared_indexer_logits" in extra:
                index_cache = extra["shared_indexer_logits"]
            if uses_mirror:
                mirror_h = extra.get("kv_mirror_h", extra.get("mirror_h", before_block.mean(-2) if hc else before_block))
            if "full_kv" in extra:
                shared_kv = {"full_kv": extra["full_kv"]}
            if block.mixer_type not in ("swa", "chunk_attn", "yoco", "yoco_pp"):
                loop_kv[layer_idx] = {"full_kv": extra["full_kv"]} if "full_kv" in extra else extra.get("kv")
            if prediction is not None:
                # Prediction branches only consume owned snapshots; their cache is discarded.
                def snapshot(value):
                    if isinstance(value, Tensor):
                        return value.clone()
                    if isinstance(value, dict):
                        return {k: snapshot(v) for k, v in value.items()}
                    if isinstance(value, tuple):
                        return tuple(snapshot(v) for v in value)
                    return value
                pred_kv = loop_kv.get(layer_idx)
                pred_cache = snapshot(cache if (uses_mirror and mirror_h is not None) or pred_kv is None else pred_kv)
                prediction, pred_loss, _ = block(prediction, token_ids=ids,
                    shared_kv=pred_cache, v0=v0, v_aug=v_aug,
                    exec_mode=exec_mode, sources=prediction_sources, extra_sources=extra_sources, step=step, embedded=embedded,
                    bridge=bridge, shared_indexer_logits=snapshot(dsa_logits),
                    mirror_h=snapshot(mirror_h), residual_scale=self.loop.residual_scale,
                    active_mask=active_mask, loop_repeats=self.loop.repeats)
                if active_mask is not None:
                    pred_mask = active_mask.unsqueeze(-1).unsqueeze(-1) if hc else active_mask.unsqueeze(-1)
                    pred_mask = pred_mask.to(prediction.dtype)
                    prediction = pred_mask * prediction + (1 - pred_mask) * before_prediction
                if step == 0 and layer_idx == self.config.loop_prelude_layers - 1:
                    prediction_prelude = prediction
                loss = loss + pred_loss
            if self.config.loop_mode == "mor":
                mask = active.unsqueeze(-1) if hc else active
                x = mask * x + (1 - mask) * before_block
            aux = aux + loss
            if block.mixer_type in ("yoco", "yoco_pp") and not cross and "kv" in extra:
                shared_kv = extra["kv"]
            if "kv" in extra:
                producer_kv[layer_idx] = extra["kv"]
            if v0 is None and self.config.residual == "value_residual":
                v0 = extra.get("v")
            if isinstance(extra.get("final_state"), Tensor):
                states.append(extra["final_state"])
            flat = x.mean(-2) if hc else x
            if collect:
                if not _is_fake(flat):
                    rms.append(float(flat.detach().float().square().mean().sqrt()))
                telemetry[f"layer_{layer_idx}/step_{step}"] = {
                    **extra.get("telemetry", {}), **getattr(block.ffn, "last_telemetry", {})}
            end_step = pos == len(plan) - 1 or plan[pos + 1][1] != step
            if end_step and not single_pass:
                before = step_start.mean(-2) if hc else step_start
                completed, loop_aux, cumulative = self.loop.complete_step(before, flat, step, cumulative)
                x = x + (completed - flat).unsqueeze(-2) if hc else completed
                flat = completed
                aux = aux + loop_aux
                if prediction is not None:
                    pred_before = pred_step_start.mean(-2) if hc else pred_step_start
                    pred_flat = prediction.mean(-2) if hc else prediction
                    if cumulative is not None and "steps" in cumulative:
                        pred_cumulative = {"steps": cumulative["steps"]} if pred_cumulative is None else {**pred_cumulative, "steps": cumulative["steps"]}
                    pred_completed, pred_loop_aux, pred_cumulative = self.loop.complete_step(pred_before, pred_flat, step, pred_cumulative)
                    prediction = prediction + (pred_completed - pred_flat).unsqueeze(-2) if hc else pred_completed
                    aux = aux + pred_loop_aux
            if end_step and self.config.loop_mode in ("ouro", "mor"):
                exit_flat = (prediction.mean(-2) if hc else prediction) if prediction is not None else flat
                if self.config.loop_mode == "mor":
                    p = torch.sigmoid(self.loop.halting_logits(exit_flat)).unsqueeze(-1)
                    aux = aux + self.config.act_ponder_weight * (active * (1 - p)).mean()
                    active = self.loop.recursion_mask(exit_flat, active.squeeze(-1)).unsqueeze(-1)
                exits.append(exit_flat)
                halts.append(self.loop.halting_logits(exit_flat))
        if self.config.loop_mode == "huginn" and self.training and self.config.huginn_backprop_loops == 0 and not single_pass:
            x = x.detach()
            if prediction is not None:
                prediction = prediction.detach()
            if midpoint is not None:
                midpoint = midpoint.detach()
            aux = aux.detach()
            states = [s.detach() for s in states]
            exits = [e.detach() for e in exits]
            halts = [h.detach() for h in halts]
        if self.ihc_final_merge is not None:
            hidden = self.ihc_final_merge(x)
            if prediction is not None:
                hidden = self.ihc_final_merge(prediction)
        else:
            hidden = (x.sum(-2) if self.config.residual_combine == "sum" else x.mean(-2)) if hc else x
            if prediction is not None:
                hidden = (prediction.sum(-2) if self.config.residual_combine == "sum" else prediction.mean(-2)) if hc else prediction
        if apply_backout and self.backout is not None and midpoint is not None:
            hidden = hidden - self.backout.to(hidden.dtype) * midpoint
        return {"hidden": hidden, "aux": aux, "states": states, "midpoint": midpoint,
                "rms": rms, "telemetry": telemetry, "exits": exits, "halts": halts}

    def _hnet_stack(self, embedded: Tensor, ids: Tensor, v_aug: Tensor | None,
                    exec_mode: str | None, collect: bool) -> dict[str, Any]:
        """Causal soft-boundary hierarchy inspired by arXiv:2507.07955.

        EMA summaries are sampled at positions 0, stride, ...; left-held decoding
        only reads summaries already available at that token. This fixed-grid
        reference is a differentiable approximation to learned hard segmentation.
        """
        prelude = self._stack(embedded, ids, v_aug, exec_mode, collect,
                              single_pass=True, layer_indices=range(1), apply_backout=False)
        fast = prelude["hidden"]
        probability = self.hnet_gate(fast).float().sigmoid()
        state = torch.zeros_like(fast[:, 0], dtype=torch.float32)
        pooled = []
        for t in range(fast.shape[1]):
            p = probability[:, t]
            state = (1 - p) * state + p * fast[:, t].float()
            pooled.append(state.to(fast.dtype))
        stride = self.config.hnet_chunk_stride
        summaries = torch.stack(pooled, 1)[:, ::stride]
        middle = self._stack(summaries, ids[:, ::stride],
                             v_aug[:, ::stride] if v_aug is not None else None,
                             exec_mode, collect, single_pass=True,
                             layer_indices=range(1, len(self.blocks) - 1),
                             initial_bridges={0: summaries}, apply_backout=False)
        positions = torch.arange(ids.shape[1], device=ids.device) // stride
        slow = middle["hidden"].index_select(1, positions)
        fused = fast + probability.to(fast.dtype) * (slow - fast)
        coda = self._stack(fused, ids, v_aug, exec_mode, collect,
                           single_pass=True, layer_indices=range(len(self.blocks) - 1, len(self.blocks)),
                           initial_bridges={0: fast}, apply_backout=False)
        midpoint = (middle["midpoint"].index_select(1, positions) if middle["midpoint"] is not None
                    else coda["midpoint"] if coda["midpoint"] is not None else prelude["midpoint"])
        if self.backout is not None and midpoint is not None:
            coda["hidden"] = coda["hidden"] - self.backout.to(coda["hidden"].dtype) * midpoint
        coda["aux"] = coda["aux"] + prelude["aux"] + middle["aux"]
        coda["states"] = prelude["states"] + middle["states"] + coda["states"]
        coda["rms"] = prelude["rms"] + middle["rms"] + coda["rms"]
        coda["telemetry"] = {**prelude["telemetry"], **middle["telemetry"], **coda["telemetry"]}
        return coda

    def _logits(self, hidden: Tensor, input_ids: Tensor | None = None) -> Tensor:
        if self.canon_readout is not None:
            hidden = self.canon_readout(hidden)
        normalized = self.final_norm(hidden)
        logits = self.lm_head(normalized)
        if self.copy_head is not None:
            logits = self.copy_head(normalized, input_ids, logits)
        cap = self.config.logit_softcap
        return apply_softcap(logits, cap, self.config.softcap_mode)

    def _packed_forward(self, input_ids, targets, cu_seqlens, exec_mode, collect_telemetry):
        """Block-diagonal causal execution with all temporal state reset per block.

        Executing blocks separately also isolates convolutions, recurrent mixers,
        copy heads and memory augmentations, which an attention mask alone cannot
        isolate. A 1-D boundary vector applies to every row of a batched input.
        """
        flat = input_ids.ndim == 1
        ids = input_ids.unsqueeze(0) if flat else input_ids
        labels = targets.unsqueeze(0) if flat and targets is not None else targets
        if ids.ndim != 2 or (labels is not None and labels.shape != ids.shape):
            raise ValueError("Packed inputs and targets must have matching token shapes")
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be a 1-D integer boundary tensor")
        boundaries = cu_seqlens.detach().cpu().tolist()
        if (len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != ids.shape[1]
                or any(a >= b for a, b in zip(boundaries, boundaries[1:]))):
            raise ValueError("cu_seqlens must strictly partition the entire token sequence")
        outputs, weights = [], []
        for start, end in zip(boundaries, boundaries[1:]):
            target = labels[:, start:end] if labels is not None else None
            outputs.append(self.forward(ids[:, start:end], target, exec_mode=exec_mode,
                                        collect_telemetry=collect_telemetry))
            weights.append(target.ne(-100).sum() if target is not None else ids.new_tensor((end - start) * ids.shape[0]))
        total = torch.stack(weights).sum().clamp_min(1)
        def average(key):
            return sum(output[key] * weight / total for output, weight in zip(outputs, weights))
        logits = torch.cat([output["logits"] for output in outputs], dim=1)
        result = {"logits": logits.squeeze(0) if flat else logits,
                  "loss": average("loss") if labels is not None else None,
                  "ce_loss": average("ce_loss") if labels is not None else None,
                  "aux_loss": average("aux_loss"),
                  "telemetry": {f"segment_{i}/{key}": value for i, output in enumerate(outputs)
                                for key, value in output["telemetry"].items()},
                  "hidden_rms": [value for output in outputs for value in output["hidden_rms"]],
                  "final_states": [value for output in outputs for value in output["final_states"]]}
        if collect_telemetry:
            # Report the worst segment ratio without retaining hidden tensors.
            result["hidden_absmax_to_rms"] = max(output["hidden_absmax_to_rms"] for output in outputs)
        return result

    def _encode(self, input_ids: Tensor, exec_mode: str | None = None,
                collect_telemetry: bool = False) -> tuple[Tensor, dict[str, Any]]:
        embedded = self.token_embedding(input_ids)
        if self.smear_gate is not None:
            shifted = F.pad(embedded[:, :-1], (0, 0, 1, 0))
            embedded = embedded + self.smear_gate.sigmoid().to(embedded.dtype) * shifted
        if self.memory is not None and not isinstance(self.memory, PLEStemMemory):
            embedded = embedded + self.memory(input_ids, embedded)
        v_aug = self.value_memory(input_ids) if self.value_memory is not None else None
        extra_sources: list[Tensor] | None = None
        if self.ngram_memory is not None:
            ngram_val = self.ngram_memory(input_ids)
            if self.config.ngram_inject == "embed":
                embedded = embedded + ngram_val
            elif self.config.ngram_inject == "source":
                if self.config.residual in DEPTH_MODES:
                    extra_sources = [ngram_val]
                else:
                    embedded = embedded + ngram_val
            elif self.config.ngram_inject == "none":
                v_aug = ngram_val if v_aug is None else (v_aug + ngram_val)
        if self.canon_embed is not None:
            embedded = self.canon_embed(embedded)
        if self.hnet_gate is not None:
            result = self._hnet_stack(embedded, input_ids, v_aug, exec_mode, collect_telemetry)
            hidden = result["hidden"]
        elif self.config.loop_mode == "deq":
            def fixed_map(state):
                nonlocal result
                result = self._stack(embedded + state, input_ids, v_aug, exec_mode,
                                     collect_telemetry, single_pass=True, extra_sources=extra_sources)
                return result["hidden"].tanh()
            result = {}
            hidden = self.loop.solve_fixed_point(fixed_map, torch.zeros_like(embedded))
        elif self.config.loop_mode == "shift1_fbt":
            # Exact causal feedback: each prefix consumes the previous token's top state.
            feedback_inputs: list[Tensor] = []
            outputs: list[Tensor] = []
            top = torch.zeros_like(embedded[:, :1])
            for t in range(input_ids.shape[1]):
                feedback_inputs.append(embedded[:, t:t + 1] + self.loop.W_fb(top))
                t_extra = [s[:, :t + 1] for s in extra_sources] if extra_sources is not None else None
                result = self._stack(torch.cat(feedback_inputs, dim=1), input_ids[:, :t + 1],
                                     v_aug[:, :t + 1] if v_aug is not None else None,
                                     exec_mode, collect_telemetry, extra_sources=t_extra)
                top = result["hidden"][:, -1:]
                outputs.append(top)
            hidden = torch.cat(outputs, dim=1)
        else:
            result = self._stack(embedded, input_ids, v_aug, exec_mode, collect_telemetry, extra_sources=extra_sources)
            hidden = result["hidden"]
        return hidden, result

    @torch.no_grad()
    def draft_mtp(self, input_ids: Tensor, num_drafts: int | None = None) -> tuple[Tensor, Tensor]:
        """Draft greedy speculative tokens and logits using parallel or sequential MTP."""
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("draft_mtp requires nonempty [batch, seq_len] input_ids")
        max_heads = int(self.config.use_mtp_heads)
        if max_heads < 1:
            raise ValueError("draft_mtp requires use_mtp_heads > 0")
        n_drafts = max_heads if num_drafts is None else int(num_drafts)
        if not 1 <= n_drafts <= max_heads:
            raise ValueError(f"num_drafts must lie in [1, {max_heads}]")
        was_training = self.training
        self.eval()
        try:
            hidden, result = self._encode(input_ids)
            last_hidden = result["exits"][-1] if self.config.loop_mode == "ouro" else hidden
            main_logits = self._logits(last_hidden, input_ids)
            h = last_hidden[:, -1:]
            next_tok = main_logits[:, -1].argmax(dim=-1)
            tokens: list[Tensor] = []
            logits_list: list[Tensor] = []
            if self.mtp_module is not None:
                for stage in self.mtp_module.stages[:n_drafts]:
                    tok_emb = self.token_embedding(next_tok.unsqueeze(1)).to(h.dtype)
                    h = stage(h, tok_emb)
                    logits_i = apply_softcap(
                        self.lm_head(self.final_norm(h[:, 0])),
                        self.config.logit_softcap,
                        self.config.softcap_mode,
                    )
                    next_tok = logits_i.argmax(dim=-1)
                    tokens.append(next_tok)
                    logits_list.append(logits_i)
            else:
                normed_h = self.final_norm(h[:, 0])
                for head in list(self.mtp_heads)[:n_drafts]:
                    logits_i = apply_softcap(
                        head(normed_h),
                        self.config.logit_softcap,
                        self.config.softcap_mode,
                    )
                    next_tok = logits_i.argmax(dim=-1)
                    tokens.append(next_tok)
                    logits_list.append(logits_i)
            return torch.stack(tokens, dim=1), torch.stack(logits_list, dim=1)
        finally:
            self.train(was_training)

    def forward(self, input_ids: Tensor, targets: Tensor | None = None, *,
                exec_mode: str | None = None, collect_telemetry: bool = False,
                cu_seqlens: Tensor | None = None) -> dict[str, Any]:
        if cu_seqlens is not None:
            return self._packed_forward(input_ids, targets, cu_seqlens, exec_mode, collect_telemetry)
        import contextlib
        sim_ctx: Any = contextlib.nullcontext()
        if getattr(self.config, "precision_sim", "fp32") != "fp32" and not _is_fake(input_ids):
            already_hooked = any(
                getattr(m, "_precision_sim_active", False)
                or any(getattr(fn, "__name__", "") == "simulate" for fn in getattr(m, "_forward_hooks", {}).values())
                for m in self.modules()
                if isinstance(m, nn.Linear)
            )
            if not already_hooked:
                from ..optim.precision import precision_sim_context
                sim_ctx = precision_sim_context(
                    self,
                    self.config.precision_sim,
                    stochastic_rounding=bool(getattr(self.config, "stochastic_rounding", False)),
                )
        ce_loss = None
        token_ce_loss = None
        with sim_ctx:
            hidden, result = self._encode(input_ids, exec_mode=exec_mode, collect_telemetry=collect_telemetry)
            exit_logits = [self._logits(h, input_ids) for h in result["exits"]] if self.config.loop_mode == "ouro" else []
            weights = None
            if exit_logits:
                weights = (self.loop.exit_distribution(result["halts"]) if self.config.ouro_exit_mode == "survival"
                           else self.loop.exit_weights(result["halts"]))
                logits = (torch.stack(exit_logits, dim=-1) * weights.unsqueeze(-2).to(exit_logits[0].dtype)).sum(-1)
            else:
                logits = self._logits(hidden, input_ids)
            aux = result["aux"]
            if targets is not None:
                if self.config.loop_mode == "ouro":
                    per_exit = [compute_lm_loss(exit_logit.float().reshape(-1, self.config.vocab_size),
                                               targets.reshape(-1), mode=self.config.lm_loss_mode, alpha=self.config.lm_loss_alpha, reduction="none").reshape_as(targets)
                                for exit_logit in exit_logits]
                    losses = torch.stack(per_exit, dim=-1)
                    valid = targets.ne(-100)
                    token_ce_loss = (weights * losses).sum(-1)
                    ce_loss = token_ce_loss.sum() / valid.sum().clamp_min(1)
                    entropy = -(weights * weights.clamp_min(1e-8).log()).sum(-1)
                    aux = aux - self.config.ouro_entropy_weight * (entropy * valid).sum() / valid.sum().clamp_min(1)
                else:
                    losses = compute_lm_loss(logits.float().reshape(-1, self.config.vocab_size),
                                             targets.reshape(-1), mode=self.config.lm_loss_mode, alpha=self.config.lm_loss_alpha, reduction="sum")
                    ce_loss = losses / targets.ne(-100).sum().clamp_min(1)
                if self.mtp_module is not None:
                    mtp_losses = self.mtp_module(hidden, targets, self.token_embedding, self.final_norm, self.lm_head)
                    if mtp_losses:
                        aux = aux + (self.config.mtp_loss_weight / len(mtp_losses)) * sum(mtp_losses)
                else:
                    for offset, head in enumerate(self.mtp_heads, 1):
                        if offset < hidden.shape[1]:
                            future = targets[:, offset:]
                            mtp_logits = head(self.final_norm(hidden[:, :-offset])).float()
                            aux = aux + (self.config.mtp_loss_weight / len(self.mtp_heads)) * compute_lm_loss(mtp_logits.reshape(-1, self.config.vocab_size),
                                future.reshape(-1), mode=self.config.lm_loss_mode, alpha=self.config.lm_loss_alpha, reduction="sum") / future.ne(-100).sum().clamp_min(1)
        if targets is not None:
            z_coef = float(getattr(self.config, "lm_z_loss_coef", 0.0))
            if z_coef > 0:
                aux = aux + z_coef * output_z_loss(logits, targets)
        output = {"logits": logits, "loss": ce_loss + aux if ce_loss is not None else None,
                  "ce_loss": ce_loss, "token_ce_loss": token_ce_loss,
                  "aux_loss": aux, "telemetry": result["telemetry"],
                  "hidden_rms": result["rms"], "final_states": result["states"]}
        if collect_telemetry and not _is_fake(hidden):
            values = hidden.detach().float()
            output["hidden_absmax_to_rms"] = float(values.abs().amax() / values.square().mean().sqrt().clamp_min(1e-30))
        return output

    def parameter_groups_by_role(self) -> dict[str, list[nn.Parameter]]:
        groups: dict[str, list[nn.Parameter]] = {key: [] for key in (
            "matrix_muon", "embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd")}
        embedding_ids = {id(m.weight) for m in self.modules() if isinstance(m, nn.Embedding)}
        for name, p in self.named_parameters():
            tag = getattr(p, "_lmhub_role", None)
            if tag in groups:
                role = tag
            elif id(p) in embedding_ids or ("inkling." in name and name.endswith(".table")):
                role = "embedding"
            elif name.endswith("scale_logits"):
                role = "gate_1d"
            elif name.startswith(("lm_head.", "mtp_heads.")):
                role = "lm_head"
            elif any(k in name for k in ("router", "routes.", "halting", "aggregators.", "output_gate", "beta_proj",
                "decay_proj", "index_", "branch_gate", "slot_proj", "alpha_proj", "dt_proj", "dt_bias",
                "compress_", "residual_maps", "depth_queries", "depth_keys", "halter", "p_copy", ".gate.",
                "forget_proj", "feedback_proj", "secondary_gate", "clock_proj", "noise_proj",
                "angle_proj", "rate_proj", "fine_forget", "wall_gate", "gau_gate", "hnet_gate")):
                role = "router"
            elif p.ndim != 2:
                role = "norm_1d" if "norm" in name or ".post" in name else "gate_1d"
            else:
                role = "matrix_muon"
            groups[role].append(p)
        ids = [id(p) for group in groups.values() for p in group]
        assert len(ids) == len(set(ids)) == len(list(self.parameters()))
        assert sum(p.numel() for group in groups.values() for p in group) == sum(p.numel() for p in self.parameters())
        return groups

    def count_params(self) -> dict[str, int]:
        """Count stored, per-token active, and untied active-depth equivalents.

        ``dense_equiv`` materializes each repeated block with its active expert
        footprint; embeddings and final projections remain shared. These are
        parameter counts, not a promise about reference-kernel compute cost.
        """
        total = sum(p.numel() for p in self.parameters())
        embeddings = {id(m.weight): m.weight for m in self.modules() if isinstance(m, nn.Embedding)}
        non_embedding = total - sum(p.numel() for p in embeddings.values())
        def expert_fraction(module: MoEFFN) -> float:
            if module.config.moe_balance in ("relu_routing", "zero_expert_top_p", "expert_choice"):
                observed = module.last_telemetry.get("moe_active_frac")
                if observed is not None and not _is_fake(observed):
                    return float(observed)
                if module.config.moe_balance == "expert_choice":
                    return module.top_k / module.num_experts
                if module.config.moe_balance == "zero_expert_top_p":
                    return float(module.config.moe_top_p)
                return 1.0
            return module.top_k / module.num_experts

        inactive = 0
        counted_experts: set[int] = set()
        for module in self.modules():
            if isinstance(module, MoEFFN):
                routed = sum(p.numel() for expert in module.experts for p in expert.parameters() if id(p) not in counted_experts)
                counted_experts.update(id(p) for expert in module.experts for p in expert.parameters())
                inactive += round(routed * (1 - expert_fraction(module)))
        active = total - inactive
        uses = [0] * len(self.blocks)
        for layer_idx, _ in self.loop.execution_plan():
            uses[layer_idx] += 1
        if self.config.loop_mode == "shift1_fbt":
            # Prefix replay computes an average of (T+1)/2 block uses per token.
            uses = [max(2, (self.config.seq_len + 1) // 2)] * len(self.blocks)
        block_ids = {id(p) for block in self.blocks for p in block.parameters()}
        unique_non_block_active = sum(p.numel() for p in self.parameters() if id(p) not in block_ids)
        dense_equiv = unique_non_block_active
        for block, count in zip(self.blocks, uses):
            block_active = sum(p.numel() for p in block.parameters())
            if isinstance(block.ffn, MoEFFN):
                routed = sum(p.numel() for expert in block.ffn.experts for p in expert.parameters())
                block_active -= round(routed * (1 - expert_fraction(block.ffn)))
            dense_equiv += count * block_active
        sparse_embeddings = {id(self.token_embedding.weight): self.token_embedding.weight}
        for memory in (self.memory, self.value_memory, self.ngram_memory):
            if memory is not None:
                sparse_embeddings.update({id(m.weight): m.weight for m in memory.modules() if isinstance(m, nn.Embedding)})
        active_non_embedding = active - sum(p.numel() for p in sparse_embeddings.values())
        # Depth counts sequential blocks, not the reduced number of token positions.
        return {"total": total, "active": active, "non_embedding": non_embedding, "dense_equiv": dense_equiv,
                "effective_depth": len(self.loop.execution_plan()), "params_active_non_embedding": active_non_embedding}

    def update_moe_biases(self) -> None:
        for module in self.modules():
            if isinstance(module, MoEFFN):
                module.update_load_balance_bias()
