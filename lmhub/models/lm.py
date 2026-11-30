"""Composable language model with residual, recurrent-depth and memory routing."""
from __future__ import annotations

from typing import Any
import inspect
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import LMConfig
from .norms import build_norm
from .mixers.hybrid import build_mixer
from .macro.residual import (HyperConnectionRouter, AttnResAggregator,
                             DepthResidualAggregator, ResidualUpdate, HC_MODES, DEPTH_MODES)
from .macro.moe import build_ffn, MoEFFN
from .macro.memory import (EngramMemory, MemoryAttentionValueAug, XGramMemory,
                           ProductKeyMemory, PLEStemMemory, CartridgePrefix, OverEmbeddingMemory)
from .mixers.modifiers import CanonABCD, CopyPasteLMHead
from .macro.looped import LoopController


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


class ModularBlock(nn.Module):
    """Two sublayers with independently parameterized residual routing."""

    def __init__(self, config: LMConfig, layer_idx: int, mixer_type: str, pe_type: str, shared_experts_pool: nn.ModuleList | None = None):
        super().__init__()
        self.config, self.layer_idx, self.mixer_type = config, layer_idx, mixer_type
        self.mixer = build_mixer(config, layer_idx, mixer_type, pe_type)
        self.ffn = build_ffn(config, layer_idx, shared_experts_pool)
        self.norm1 = build_norm(config.norm, config.d_model, config.norm_eps)
        self.norm2 = build_norm(config.norm, config.d_model, config.norm_eps)
        self.post1 = build_norm(config.norm, config.d_model, config.norm_eps) if config.residual == "perinorm" else nn.Identity()
        self.post2 = build_norm(config.norm, config.d_model, config.norm_eps) if config.residual == "perinorm" else nn.Identity()
        self.dropout = nn.Dropout(config.dropout)
        self.carving_weights = nn.Parameter(torch.ones(2)) if config.carving_gates else None
        self.alpha = (2 * config.n_layers) ** 0.25 if config.residual == "deepnorm" else 1.0
        self.hc = config.residual in HC_MODES
        self.attnres = config.residual in DEPTH_MODES
        self.residual_update = ResidualUpdate(config) if not (self.hc or self.attnres) else None
        self.canon = nn.ModuleList(CanonABCD(config.d_model, config.conv_kernel_size) for _ in range(4)) if config.canon_abcd else None
        self.x0_lambdas = nn.Parameter(torch.zeros(2)) if config.use_resid_x0_lambdas else None
        self.mixer_keywords = inspect.signature(self.mixer.forward).parameters
        self.mixer_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in self.mixer_keywords.values())
        if self.hc:
            self.routes = nn.ModuleList([
                HyperConnectionRouter(config.d_model, config.hc_streams,
                                      config.residual, config.mhc_sinkhorn_iters, active_streams=config.xhc_active_streams)
                for _ in range(2)
            ])
        if self.hc and config.residual == "simple_hc":
            self.routes[1] = self.routes[0]
        if self.attnres:
            size = max(1, (2 * config.n_layers + config.attnres_blocks - 1)
                       // config.attnres_blocks) if config.residual == "block_attnres" else None
            self.aggregators = nn.ModuleList([
                DepthResidualAggregator(config, 1 + 2 * config.n_layers * max(1, config.loop_repeats, config.circle_max_steps), size)
                for _ in range(2)
            ])

            if not config.attnres_separate_sublayers:
                self.aggregators[1] = self.aggregators[0]
            if config.loop_untie_attnres_queries:
                self.loop_aggregators = nn.ModuleList()
                for _ in range(max(config.loop_repeats, config.circle_max_steps)):
                    pair = nn.ModuleList(DepthResidualAggregator(config,
                        1 + 2 * config.n_layers * max(1, config.loop_repeats, config.circle_max_steps), size)
                        for _ in range(2))
                    if not config.attnres_separate_sublayers:
                        pair[1] = pair[0]
                    self.loop_aggregators.append(pair)

    def forward(self, x: Tensor, *, token_ids: Tensor | None = None,
                shared_kv: Any = None, v0: Tensor | None = None,
                v_aug: Tensor | None = None, exec_mode: str | None = None,
                sources: list[Tensor] | None = None,
                residual_scale: float = 1.0, step: int = 0,
                embedded: Tensor | None = None, bridge: Tensor | None = None,
                shared_indexer_logits: Tensor | None = None,
                mirror_h: Tensor | None = None) -> tuple[Tensor, Tensor, dict[str, Any]]:
        if v_aug is not None and v_aug.ndim == 3:
            b, t, _ = v_aug.shape
            v_aug = v_aug.reshape(b, t, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
            v_aug = v_aug.repeat_interleave(self.config.n_heads // self.config.n_kv_heads, dim=1)
        aux = x.new_zeros((), dtype=torch.float32)
        if self.carving_weights is not None:
            aux = aux + self.config.carving_l1_coef * self.carving_weights.clamp(0.0, 1.0).mean()
        extras: dict[str, Any] = {}
        gate_src = x.mean(dim=-2) if self.hc else x
        for idx, norm in enumerate((self.norm1, self.norm2)):
            ctx = None
            if self.hc:
                branch, ctx = self.routes[idx].read(x, gate_src=gate_src if self.config.residual == "simple_hc" else None)
            elif self.attnres:
                if sources is None:
                    raise ValueError("Attention residuals require a shared depth-source list")
                branch = (self.loop_aggregators[step] if hasattr(self, "loop_aggregators") else self.aggregators)[idx](sources)
            else:
                branch = x
            residual_input = branch
            if self.canon is not None:
                branch = self.canon[2 * idx](branch)
            if self.config.residual not in ("postnorm", "deepnorm"):
                branch = norm(branch)
            if idx == 0:
                kwargs = dict(shared_kv=shared_kv, v0=v0, v_aug=v_aug, exec_mode=exec_mode,
                              token_ids=token_ids, shared_indexer_logits=shared_indexer_logits,
                              mirror_h=mirror_h)
                out, loss, extras = self.mixer(branch, **{k: v for k, v in kwargs.items()
                    if self.mixer_var_kwargs or k in self.mixer_keywords})
            else:
                out, loss = self.ffn(branch, token_ids=token_ids)
            aux = aux + loss
            if self.canon is not None:
                out = self.canon[2 * idx + 1](out)
            if self.x0_lambdas is not None and embedded is not None:
                out = out + self.x0_lambdas[idx].to(out.dtype) * embedded
            if self.config.residual == "perinorm":
                out = (self.post1 if idx == 0 else self.post2)(out)
            if self.carving_weights is not None:
                out = out * self.carving_weights[idx].clamp(0.0, 1.0)
            out = self.dropout(out) * residual_scale
            if self.hc:
                x = self.routes[idx].write(x, out, ctx)
            elif self.attnres:
                sources.append(out)
                x = residual_input + out
            else:
                x = self.residual_update(self.alpha * x, out, bridge=bridge)
                if self.config.residual in ("postnorm", "deepnorm"):
                    x = norm(x)
        return x, aux, extras


class ModularLM(nn.Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        memory_types = {"engram": EngramMemory, "xgram": XGramMemory, "pkm": ProductKeyMemory,
                        "ple_stem": PLEStemMemory, "cartridge": CartridgePrefix, "oe": OverEmbeddingMemory}
        self.memory = memory_types[config.memory_aug](config) if config.memory_aug in memory_types else None
        self.value_memory = MemoryAttentionValueAug(config) if config.memory_aug == "memory_attn" else None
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
        self.loop = LoopController(config)
        self.final_norm = build_norm(config.norm, config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        nn.init.normal_(self.token_embedding.weight, std=config.init_std)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.init_std)

        self.copy_head = CopyPasteLMHead(config.d_model, config.vocab_size) if config.use_cplm_head else None
        if self.copy_head is not None:
            self.copy_head.lm_head = self.lm_head
        self.mtp_heads = nn.ModuleList(nn.Linear(config.d_model, config.vocab_size, bias=False)
                                       for _ in range(config.use_mtp_heads))
        self.smear_gate = nn.Parameter(torch.zeros(config.d_model)) if config.use_smear else None
        self.backout = nn.Parameter(torch.zeros(config.d_model)) if config.use_backout else None
        self.sps_token = nn.Parameter(torch.zeros(config.d_model)) if config.use_sps_stream else None
        if config.zero_init_residual:
            for block in self.blocks:
                for name, module in block.named_modules():
                    if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in ("out_proj", "o_proj", "w_down", "down_proj"):
                        nn.init.zeros_(module.weight)
        if config.weight_sparsity_2_4:
            from torch.nn.utils import parametrize
            matrix_ids = {id(p) for p in self.parameter_groups_by_role()["matrix_muon"]}
            for module in list(self.modules()):
                if isinstance(module, nn.Linear) and id(module.weight) in matrix_ids:
                    parametrize.register_parametrization(module, "weight", _Sparse24())

    def set_step(self, step: int) -> None:
        for module in self.modules():
            if module is not self and callable(getattr(module, "set_step", None)):
                module.set_step(step)

    def _stack(self, embedded: Tensor, ids: Tensor, v_aug: Tensor | None,
               exec_mode: str | None, collect: bool, single_pass: bool = False) -> dict[str, Any]:
        x = embedded
        hc = self.config.residual in HC_MODES
        if hc:
            x = x.unsqueeze(-2).expand(*x.shape[:-1], self.config.hc_streams, x.shape[-1])
        sources = [embedded]
        aux = embedded.new_zeros((), dtype=torch.float32)
        shared_kv = v0 = None
        index_cache = mirror_h = None
        layer_bridges: dict[int, Tensor] = {}
        loop_kv: dict[int, Any] = {}
        midpoint = None
        prediction = embedded + self.sps_token if self.sps_token is not None else None
        if prediction is not None and hc:
            prediction = prediction.unsqueeze(-2).expand_as(x)
        prediction_sources = [embedded]
        cumulative = None
        step_start = x
        states: list[Tensor] = []
        rms: list[float] = []
        telemetry: dict[str, Any] = {}
        exits: list[Tensor] = []
        halts: list[Tensor] = []
        previous_step = -1
        active = torch.ones_like(ids, dtype=embedded.dtype).unsqueeze(-1)
        previous_exit = x
        plan = [(i, 0) for i in range(len(self.blocks))] if single_pass else self.loop.execution_plan()
        total_steps = max(step for _, step in plan) + 1
        truncate = self.config.loop_truncate_bptt
        for pos, (layer_idx, step) in enumerate(plan):
            block = self.blocks[layer_idx]
            if step != previous_step:
                if cumulative is not None and "recurrence" in cumulative:
                    recurrence = cumulative["recurrence"]
                    x = x + (recurrence - x.mean(-2)).unsqueeze(-2) if hc else recurrence
                if 0 < truncate < total_steps and step == total_steps - truncate:
                    x = x.detach()
                    sources = [source.detach() for source in sources]
                    prediction_sources = [source.detach() for source in prediction_sources]
                    prediction = prediction.detach() if prediction is not None else None
                    aux = aux.detach()
                step_start = x
                flat = x.mean(-2) if hc else x
                loop_input = self.loop.reembed(flat, self.token_embedding.weight) if self.config.loop_mode == "discoloop" and step > 0 else flat
                stepped = self.loop.step_input(loop_input, embedded, step)
                delta = stepped - flat
                if self.config.loop_mode == "mor":
                    delta = delta * active
                if self.config.loop_mode == "huginn":
                    x = stepped.unsqueeze(-2) + (x - flat.unsqueeze(-2)).detach() if hc else stepped
                    if self.training and step == max(0, self.loop.repeats - self.config.huginn_backprop_loops):
                        step_start = step_start.detach()
                else:
                    x = x + delta.unsqueeze(-2) if hc else x + delta
                if not self.config.loop_share_global_kv or block.mixer_type == "swa":
                    shared_kv = None
                previous_step = step
            cross = block.mixer_type in ("yoco", "yoco_pp") and layer_idx >= self.config.n_layers // 2
            before_block = x
            if isinstance(self.memory, PLEStemMemory):
                addition = self.memory(ids, x.mean(-2) if hc else x, layer_idx=layer_idx)
                x = x + (addition.unsqueeze(-2) if hc else addition)
            cache = shared_kv if cross or block.mixer_type == "hysparse2" else None
            if (self.config.loop_mode == "plt" or self.config.loop_share_global_kv) and step > 0 and block.mixer_type != "swa":
                cache = loop_kv.get(layer_idx, cache)
            if block.mixer_type == "kv_mirror" and mirror_h is not None:
                cache = {"kv_mirror_h": mirror_h}
            bridge = layer_bridges.get(self.config.n_layers - 1 - layer_idx)
            x, loss, extra = block(x, token_ids=ids, shared_kv=cache,
                                  v0=v0, v_aug=v_aug, exec_mode=exec_mode, step=step,
                                  embedded=embedded, bridge=bridge, shared_indexer_logits=index_cache if block.mixer_type == "dsa" else None,
                                  mirror_h=mirror_h, sources=sources, residual_scale=self.loop.residual_scale)
            if layer_idx < self.config.n_layers // 2:
                layer_bridges[layer_idx] = x
            if layer_idx == self.config.n_layers // 2:
                midpoint = x.mean(-2) if hc else x
            if self.config.dsa_share_indexer and "shared_indexer_logits" in extra:
                index_cache = extra["shared_indexer_logits"]
            if block.mixer_type == "kv_mirror":
                mirror_h = extra.get("kv_mirror_h", extra.get("mirror_h", before_block.mean(-2) if hc else before_block))
            if "full_kv" in extra:
                shared_kv = {"full_kv": extra["full_kv"]}
            if block.mixer_type != "swa":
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
                prediction, pred_loss, _ = block(prediction, token_ids=ids,
                    shared_kv=snapshot(loop_kv.get(layer_idx)), v0=v0, v_aug=v_aug,
                    exec_mode=exec_mode, sources=prediction_sources, step=step, embedded=embedded)
                loss = loss + pred_loss
            if self.config.loop_mode == "mor":
                mask = active.unsqueeze(-1) if hc else active
                x = mask * x + (1 - mask) * before_block
            aux = aux + loss
            if block.mixer_type in ("yoco", "yoco_pp") and not cross and "kv" in extra:
                shared_kv = extra["kv"]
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
            if end_step and self.config.loop_mode in ("ouro", "mor"):
                if self.config.loop_mode == "mor":
                    mask = active.unsqueeze(-1) if hc else active
                    x = mask * x + (1 - mask) * previous_exit
                    previous_exit = x
                    flat = x.mean(-2) if hc else x
                    p = torch.sigmoid(self.loop.halting_logits(flat)).unsqueeze(-1)
                    keep = (p < 0.5).to(p.dtype)
                    active = active * (keep + (1 - p) - (1 - p).detach()).to(active.dtype)
                exits.append(flat)
                halts.append(self.loop.halting_logits(flat))
        hidden = (x.sum(-2) if self.config.residual_combine == "sum" else x.mean(-2)) if hc else x
        if prediction is not None:
            hidden = prediction.mean(-2) if hc else prediction
        if self.backout is not None and midpoint is not None:
            hidden = hidden - self.backout.to(hidden.dtype) * midpoint
        return {"hidden": hidden, "aux": aux, "states": states,
                "rms": rms, "telemetry": telemetry, "exits": exits, "halts": halts}

    def _logits(self, hidden: Tensor, input_ids: Tensor | None = None) -> Tensor:
        normalized = self.final_norm(hidden)
        logits = self.lm_head(normalized)
        if self.copy_head is not None:
            logits = self.copy_head(normalized, input_ids, logits)
        cap = self.config.logit_softcap
        return cap * torch.tanh(logits / cap) if cap > 0 else logits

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

    def forward(self, input_ids: Tensor, targets: Tensor | None = None, *,
                exec_mode: str | None = None, collect_telemetry: bool = False,
                cu_seqlens: Tensor | None = None) -> dict[str, Any]:
        if cu_seqlens is not None:
            return self._packed_forward(input_ids, targets, cu_seqlens, exec_mode, collect_telemetry)
        embedded = self.token_embedding(input_ids)
        if self.smear_gate is not None:
            shifted = F.pad(embedded[:, :-1], (0, 0, 1, 0))
            embedded = embedded + self.smear_gate.sigmoid().to(embedded.dtype) * shifted
        if self.memory is not None and not isinstance(self.memory, PLEStemMemory):
            embedded = embedded + self.memory(input_ids, embedded)
        v_aug = self.value_memory(input_ids) if self.value_memory is not None else None
        if self.config.loop_mode == "deq":
            def fixed_map(state):
                nonlocal result
                result = self._stack(embedded + state, input_ids, v_aug, exec_mode,
                                     collect_telemetry, single_pass=True)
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
                result = self._stack(torch.cat(feedback_inputs, dim=1), input_ids[:, :t + 1],
                                     v_aug[:, :t + 1] if v_aug is not None else None,
                                     exec_mode, collect_telemetry)
                top = result["hidden"][:, -1:]
                outputs.append(top)
            hidden = torch.cat(outputs, dim=1)
        else:
            result = self._stack(embedded, input_ids, v_aug, exec_mode, collect_telemetry)
            hidden = result["hidden"]
        logits = self._logits(hidden, input_ids)
        ce_loss = None
        aux = result["aux"]
        if targets is not None:
            if self.config.loop_mode == "ouro":
                per_exit = [F.cross_entropy(self._logits(h, input_ids).float().reshape(-1, self.config.vocab_size),
                                           targets.reshape(-1), reduction="none").reshape_as(targets)
                            for h in result["exits"]]
                weights = self.loop.exit_weights(result["halts"])
                losses = torch.stack(per_exit, dim=-1)
                valid = targets.ne(-100)
                ce_loss = (weights * losses).sum(-1).sum() / valid.sum().clamp_min(1)
                entropy = -(weights * weights.clamp_min(1e-8).log()).sum(-1)
                aux = aux - self.config.ouro_entropy_weight * (entropy * valid).sum() / valid.sum().clamp_min(1)
            else:
                losses = F.cross_entropy(logits.float().reshape(-1, self.config.vocab_size),
                                         targets.reshape(-1), reduction="sum")
                ce_loss = losses / targets.ne(-100).sum().clamp_min(1)
            for offset, head in enumerate(self.mtp_heads, 1):
                if offset < hidden.shape[1]:
                    future = targets[:, offset:]
                    mtp_logits = head(self.final_norm(hidden[:, :-offset])).float()
                    aux = aux + F.cross_entropy(mtp_logits.reshape(-1, self.config.vocab_size),
                        future.reshape(-1), reduction="sum") / future.ne(-100).sum().clamp_min(1)
        output = {"logits": logits, "loss": ce_loss + aux if ce_loss is not None else None,
                  "ce_loss": ce_loss, "aux_loss": aux, "telemetry": result["telemetry"],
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
            elif id(p) in embedding_ids:
                role = "embedding"
            elif name.startswith(("lm_head.", "mtp_heads.")):
                role = "lm_head"
            elif any(k in name for k in ("router", "routes.", "halting", "aggregators.", "output_gate", "beta_proj",
                "decay_proj", "index_", "branch_gate", "slot_proj", "alpha_proj", "dt_proj", "dt_bias",
                "compress_", "residual_maps", "depth_queries", "depth_keys", "halter", "p_copy", ".gate.")):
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
        inactive = 0
        counted_experts: set[int] = set()
        for module in self.modules():
            if isinstance(module, MoEFFN):
                routed = sum(p.numel() for expert in module.experts for p in expert.parameters() if id(p) not in counted_experts)
                counted_experts.update(id(p) for expert in module.experts for p in expert.parameters())
                inactive += routed * (self.config.moe_num_experts - self.config.moe_top_k) // self.config.moe_num_experts
        active = total - inactive
        uses = [0] * len(self.blocks)
        for layer_idx, _ in self.loop.execution_plan():
            uses[layer_idx] += 1
        if self.config.loop_mode == "shift1_fbt":
            # Prefix replay computes an average of (T+1)/2 block uses per token.
            uses = [max(2, (self.config.seq_len + 1) // 2)] * len(self.blocks)
        dense_equiv = active
        for block, count in zip(self.blocks, uses):
            block_active = sum(p.numel() for p in block.parameters())
            if isinstance(block.ffn, MoEFFN):
                routed = sum(p.numel() for expert in block.ffn.experts for p in expert.parameters())
                block_active -= routed * (self.config.moe_num_experts - self.config.moe_top_k) // self.config.moe_num_experts
            dense_equiv += (count - 1) * block_active
        return {"total": total, "active": active, "non_embedding": non_embedding, "dense_equiv": dense_equiv}

    def update_moe_biases(self) -> None:
        for module in self.modules():
            if isinstance(module, MoEFFN):
                module.update_load_balance_bias()
