"""Execution schedules and differentiable exit helpers for tied depth."""
from __future__ import annotations

import math
from collections.abc import Callable
import torch.nn.functional as F
import torch
from torch import Tensor, nn

from ..config import LMConfig


class DeltaDepthHalter(nn.Module):
    """Token-local halting hazard inferred from the change over a ring turn."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.proj = nn.Linear(width, 1)
        self.proj.weight._lmhub_role = "router"
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, previous: Tensor, current: Tensor) -> Tensor:
        delta = (current.float() - previous.float()).abs()
        with torch.autocast(device_type=current.device.type, enabled=False):
            return F.linear(delta, self.proj.weight.float(), self.proj.bias.float()).squeeze(-1)


class LoopController(nn.Module):
    """Separate recurrence policy from transformer block implementation.

    ``step_input`` is called once at each full-stack/core pass boundary (not
    before every block). ``execution_plan`` keeps prelude and coda untied.
    """

    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.config = config
        self.mode = config.loop_mode
        self.repeats = (config.circle_max_steps or config.loop_repeats) if self.mode == "circle" else config.loop_repeats
        if self.repeats < 1:
            raise ValueError("loop_repeats must be positive")
        if self.mode not in {"yoco_u", "none", "abcabc", "aabbcc", "prc", "ouro", "mor", "deeploop", "shift1_fbt", "fixed_recursive", "ut_act", "loopformer", "circle", "benice", "plt", "discoloop", "foil", "huginn", "fbt_shortcut", "deq"}:
            raise ValueError(f"Unknown loop mode: {self.mode}")
        if self.mode in {"prc", "fixed_recursive"}:
            if config.loop_prelude_layers + config.loop_coda_layers >= config.n_layers:
                raise ValueError("Recursive core requires layers between prelude and coda")
            config.validate()
        self.residual_scale = 1 / math.sqrt(2 * self.repeats) if self.mode == "deeploop" else 1.0
        self.step_embeddings = nn.Embedding(self.repeats, config.d_model) if self.mode not in {"none", "fixed_recursive", "deq"} else None
        if self.step_embeddings is not None:
            nn.init.normal_(self.step_embeddings.weight, std=config.init_std)
        self.halt = nn.Linear(config.d_model, 1) if self.mode in {"ouro", "mor", "ut_act", "benice"} else None
        if self.halt is not None:
            nn.init.zeros_(self.halt.weight)
            nn.init.constant_(self.halt.bias, -1.0 if self.mode == "mor" else 0.0)
            self.halt.weight._lmhub_role = "router"
            self.halt.bias._lmhub_role = "router"
        self.W_fb = nn.Linear(config.d_model, config.d_model, bias=False) if self.mode in {"shift1_fbt", "fbt_shortcut"} else None
        if self.W_fb is not None:
            nn.init.zeros_(self.W_fb.weight)

        self.iter_adaln = nn.Embedding(self.repeats, 2 * config.d_model) if config.loop_iter_adaln else None
        if self.iter_adaln is not None:
            nn.init.zeros_(self.iter_adaln.weight)

        self.delta_halter = DeltaDepthHalter(config.d_model) if self.mode == "circle" else None
        self.loop_condition = nn.Linear(config.d_model, config.d_model, bias=False) if self.mode == "loopformer" else None
        self.shortcut_gate = nn.Parameter(torch.zeros(config.d_model)) if self.mode == "fbt_shortcut" else None

    def execution_plan(self) -> list[tuple[int, int]]:
        return self.plan(self.config)

    @staticmethod
    def plan(config: LMConfig) -> list[tuple[int, int]]:
        mode = config.loop_mode
        n = config.n_layers
        repeats = (config.circle_max_steps or config.loop_repeats) if mode == "circle" else config.loop_repeats
        if mode in {"none", "shift1_fbt"}:
            return [(layer, 0) for layer in range(n)]
        if mode == "yoco_u":
            mid = n // 2
            return [(layer, step) for step in range(repeats) for layer in range(mid)] + [(layer, repeats - 1) for layer in range(mid, n)]
        if mode == "aabbcc":
            return [(layer, step) for layer in range(n) for step in range(repeats)]
        if mode in {"prc", "fixed_recursive"}:
            pre, end = config.loop_prelude_layers, n - config.loop_coda_layers
            return ([(layer, 0) for layer in range(pre)]
                    + [(layer, step) for step in range(repeats) for layer in range(pre, end)]
                    + [(layer, repeats - 1) for layer in range(end, n)])
        if mode == "circle":
            return [((layer + step) % n, step) for step in range(repeats) for layer in range(n)]
        return [(layer, step) for step in range(repeats) for layer in range(n)]

    def step_input(self, x: Tensor, embedded: Tensor, step: int) -> Tensor:
        if step < 0 or step >= self.repeats:
            raise ValueError("Recursion step outside configured range")
        if (self.mode == "huginn" and self.training
                and self.repeats > self.config.huginn_backprop_loops
                and step > 0 and step == self.repeats - self.config.huginn_backprop_loops):
            x = x.detach()
        if self.mode == "fbt_shortcut" and step > 0:
            x = self.feedback(embedded, x) + self.shortcut_gate.sigmoid().to(x.dtype) * x
        if self.mode == "loopformer":
            condition = self.loop_condition(self.step_embeddings.weight[step]).to(x.dtype)
            x = x * (1 + self.config.loopformer_mod_bound * condition.tanh())
        if (self.config.loop_input_injection and step > 0
                and (self.mode == "prc" or (self.mode == "fixed_recursive" and self.config.loop_truncate_bptt > 0
                    and self.config.loop_prelude_layers > 0))):
            x = x + embedded
        if self.step_embeddings is not None and self.mode not in ("shift1_fbt", "loopformer"):
            x = x + self.step_embeddings.weight[step].to(x.dtype)
        if self.iter_adaln is not None:
            scale, shift = self.iter_adaln.weight[step].to(x.dtype).chunk(2)
            x = F.layer_norm(x, (self.config.d_model,), eps=self.config.norm_eps) * (1 + scale) + shift
        return x

    def halting_logits(self, x: Tensor) -> Tensor:
        if self.halt is None:
            return x.new_zeros(x.shape[:-1])
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.float(), self.halt.weight.float(), self.halt.bias.float()).squeeze(-1)

    def feedback(self, x: Tensor, top: Tensor) -> Tensor:
        """Shift top-layer states right, never letting position t see top[t]."""
        if self.W_fb is None:
            return x
        shifted = torch.cat((torch.zeros_like(top[:, :1]), top[:, :-1]), dim=1)
        return x + self.W_fb(shifted)

    def exit_weights(self, logits: list[Tensor]) -> Tensor:
        """Normalized per-token distribution over all Ouro exits (..., R)."""
        if not logits:
            raise ValueError("At least one exit is required")
        return torch.stack(logits, dim=-1).float().softmax(-1)

    def exit_distribution(self, logits: list[Tensor]) -> Tensor:
        """Survival-hazard exits; the last exit consumes all remaining mass."""
        if not logits:
            raise ValueError("At least one exit is required")
        hazard = torch.stack(logits, -1).float().sigmoid()
        hazard = torch.cat((hazard[..., :-1], torch.ones_like(hazard[..., -1:])), -1)
        survival = torch.cat((torch.ones_like(hazard[..., :1]), (1 - hazard[..., :-1]).cumprod(-1)), -1)
        return survival * hazard

    def reembed(self, x: Tensor, embedding_weight: Tensor) -> Tensor:
        """Soft discrete bottleneck over a small token shortlist, position-local."""
        if self.mode != "discoloop":
            return x
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), embedding_weight.float()) / math.sqrt(x.shape[-1])
            values, indices = logits.topk(min(4, embedding_weight.shape[0]), dim=-1)
            tokens = F.embedding(indices, embedding_weight.float())
            return (tokens * values.softmax(-1).unsqueeze(-1)).sum(-2).to(x.dtype)

    def complete_step(self, previous: Tensor, current: Tensor, step: int,
                      state: dict[str, Tensor] | None = None
                      ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Finish one full recurrence, preserving exited token states.

        The caller owns ``state`` for one forward pass. ACT returns the weighted
        running state and stores ``recurrence`` for the next unrolled step.
        """
        state = {} if state is None else state
        aux = current.new_zeros((), dtype=torch.float32)
        if self.mode == "huginn":
            if "steps" not in state:
                if self.training:
                    noise = torch.randn((*current.shape[:-2], 1, 1), device=current.device)
                    steps = (self.config.huginn_mean * (self.config.huginn_sigma * noise).exp()).round()
                else:
                    steps = current.new_full((*current.shape[:-2], 1, 1), self.config.huginn_mean)
                state["steps"] = steps.clamp(1, self.repeats)
            bounded = previous + (current - previous).tanh()
            current = torch.where(step < state["steps"], bounded, previous)
        elif self.mode in {"ut_act", "circle", "benice"}:
            mass = state.get("mass", torch.zeros_like(current[..., 0], dtype=torch.float32))
            if self.mode == "circle":
                probability = self.delta_halter(previous, current).sigmoid()
            else:
                probability = self.halting_logits(current).float().sigmoid()
            active = mass < self.config.act_threshold
            final = step == self.repeats - 1
            remainder = 1 - mass
            take_remainder = (mass + probability >= self.config.act_threshold) | final
            weight = torch.where(take_remainder, remainder, probability) * active
            state["mass"] = mass + weight
            accumulated = state.get("accumulated", torch.zeros_like(current))
            accumulated = accumulated + weight.to(current.dtype).unsqueeze(-1) * current
            state["accumulated"] = accumulated
            state["recurrence"] = torch.where(active.unsqueeze(-1), current, previous)
            if self.mode == "ut_act":
                aux = self.config.act_ponder_weight * (active.float() + weight * take_remainder).mean()
            elif self.mode == "benice":
                # Penalize unnecessary depth in proportion to update magnitude.
                aux = self.config.act_ponder_weight * (weight * (current.float() - previous.float()).square().mean(-1)).mean()
            current = accumulated + (1 - state["mass"]).to(current.dtype).unsqueeze(-1) * current
        elif self.mode == "deq":
            current = previous.lerp(current, 0.5)
        return current, aux, state

    def solve_fixed_point(self, function: Callable[[Tensor], Tensor], initial: Tensor) -> Tensor:
        """Damped fixed-point solve and one-term Neumann adjoint correction.

        Forward iterations do not retain a graph. Two differentiable evaluations
        produce the approximation dL/dtheta = g (I + J) df/dtheta.
        """
        with torch.no_grad():
            fixed = initial
            for _ in range(self.repeats):
                fixed = fixed.lerp(function(fixed), 0.5)
        if not torch.is_grad_enabled():
            return fixed
        first = function(fixed.detach())
        second = function(first)
        # Preserve the solver value while retaining the two-step gradient.
        return fixed + second - second.detach()

    def multi_exit_loss(self, losses: list[Tensor], logits: list[Tensor],
                        entropy_coef: float = 0.01) -> tuple[Tensor, Tensor]:
        """Weighted token CE and negative entropy regularizer over every exit."""
        if len(losses) != len(logits):
            raise ValueError("Every exit must supply a loss and a halting logit")
        weights = self.exit_distribution(logits) if self.config.ouro_exit_mode == "survival" else self.exit_weights(logits)
        weighted = (torch.stack(losses, -1).float() * weights).sum(-1).mean()
        negative_entropy = (weights * weights.clamp_min(1e-8).log()).sum(-1).mean()
        return weighted, entropy_coef * negative_entropy

    def recursion_mask(self, x: Tensor, active: Tensor | None = None) -> Tensor:
        """Monotone token continuation mask, with straight-through gradients.

        In dense reference execution callers retain exited token states using
        this mask; sparse kernels may skip their computation entirely.
        """
        probability = 1 - self.halting_logits(x).float().sigmoid()
        hard = (probability > 0.5).to(probability.dtype)
        continuation = hard + probability - probability.detach() if self.training else hard
        if active is not None:
            continuation = continuation * active
        return continuation.to(x.dtype)
