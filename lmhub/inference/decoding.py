"""Small CPU reference implementations of serving and decoding mechanisms.

Prefix caching stores caller-provided block payloads, not synthetic hit estimates.
Speculative verification provides both greedy acceptance and distribution-
preserving stochastic acceptance/residual sampling. Latent thoughts reuse ModularLM's actual stack
and append hidden states as continuous embeddings; full prefixes are recomputed.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from ..models.lm import ModularLM


@dataclass
class _PrefixNode:
    children: dict[Hashable, '_PrefixNode'] = field(default_factory=dict)
    value: Any = None


class RadixPrefixCache:
    """Radix tree over hashable block keys, sharing prefixes across sessions.

    ``lookup`` returns (matched block count, payloads). Hits and misses count
    blocks, including all unmatched suffix blocks. Payloads can be KV tensors;
    ownership/lifetime and eviction are deliberately left to the caller.
    """

    def __init__(self) -> None:
        self.root = _PrefixNode()
        self.hits = self.misses = self.requests = 0

    def insert(self, block_keys: Sequence[Hashable], values: Sequence[Any] | None = None) -> None:
        if values is not None and len(values) != len(block_keys):
            raise ValueError('Provide one payload per block key')
        node = self.root
        for i, key in enumerate(block_keys):
            node = node.children.setdefault(key, _PrefixNode())
            if values is not None:
                node.value = values[i]

    def lookup(self, block_keys: Sequence[Hashable]) -> tuple[int, list[Any]]:
        node, values = self.root, []
        for key in block_keys:
            if key not in node.children:
                break
            node = node.children[key]
            values.append(node.value)
        matched = len(values)
        self.requests += 1
        self.hits += matched
        self.misses += len(block_keys) - matched
        return matched, values

    @property
    def hit_rate(self) -> float:
        return self.hits / max(1, self.hits + self.misses)

    def stats(self) -> dict[str, int | float]:
        return {'hits': self.hits, 'misses': self.misses,
                'requests': self.requests, 'hit_rate': self.hit_rate}

    def clear(self) -> None:
        self.root = _PrefixNode()
        self.hits = self.misses = self.requests = 0


def batch_invariant_linear_reduce(x: Tensor, weight: Tensor, tile_k: int = 16) -> Tensor:
    """Compute x @ weight.T with a batch-independent FP32 accumulation order.

    This deliberately slow reference never invokes shape-selected GEMM kernels.
    Each tile and its K elements are added in fixed order. FP64 inputs retain
    FP64 accumulation; lower precision inputs accumulate in FP32.
    """
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError('Expected x[..., K] and weight[O, K]')
    if tile_k < 1 or x.device != weight.device:
        raise ValueError('tile_k must be positive and devices must match')
    dtype = torch.promote_types(x.dtype, weight.dtype)
    if not dtype.is_floating_point:
        raise TypeError('Floating point inputs are required')
    accum_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    a, w = x.to(accum_dtype), weight.to(accum_dtype)
    result = torch.zeros((*x.shape[:-1], weight.shape[0]), device=x.device, dtype=accum_dtype)
    for start in range(0, x.shape[-1], tile_k):
        subtotal = torch.zeros_like(result)
        for k in range(start, min(start + tile_k, x.shape[-1])):
            subtotal = subtotal + a[..., k, None] * w[:, k]
        result = result + subtotal
    return result.to(dtype)


def batch_invariant_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """RMSNorm with a fixed-order FP32 last-dimension reduction.

    Each feature is accumulated in the same order regardless of batch shape;
    the result retains x's dtype. This is a portable reference, not a fused kernel.
    """
    if x.ndim < 1 or x.shape[-1] == 0 or weight.shape != (x.shape[-1],):
        raise ValueError('Expected x[..., D] and weight[D] with D > 0')
    if x.device != weight.device or not eps > 0:
        raise ValueError('Devices must match and eps must be positive')
    if not x.is_floating_point() or not weight.is_floating_point():
        raise TypeError('Floating point inputs are required')
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        squared_sum = torch.zeros_like(xf[..., :1])
        for k in range(x.shape[-1]):
            squared_sum = squared_sum + xf[..., k:k + 1].square()
        scale = torch.rsqrt(squared_sum / x.shape[-1] + eps)
        return (xf * scale * weight.float()).to(x.dtype)


def sample_deterministic_fp64(logits: Tensor, temperature: float = 1.0,
                              top_p: float = 0.95, min_p: float = 0.05,
                              generator: torch.Generator | None = None) -> Tensor:
    """FP64 Gumbel-max after nucleus and relative-probability filtering.

    A seeded generator makes repeated calls reproducible on the same backend.
    MPS uses CPU arithmetic because MPS does not support FP64 (use a CPU RNG).
    This does not promise identical streams under arbitrary batch regrouping.
    """
    if temperature < 0 or not 0 < top_p <= 1 or not 0 <= min_p <= 1:
        raise ValueError('Require temperature >= 0, top_p in (0,1], min_p in [0,1]')
    if logits.ndim < 1 or logits.shape[-1] == 0:
        raise ValueError('A nonempty vocabulary dimension is required')
    device = torch.device('cpu') if logits.device.type == 'mps' else logits.device
    scores = logits.to(device=device, dtype=torch.float64)
    if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any(-1).all():
        raise ValueError('Each row needs finite logits, without NaN or positive infinity')
    if temperature == 0:
        return scores.argmax(-1).to(logits.device)
    scores = scores / temperature
    ordered, indices = scores.sort(dim=-1, descending=True, stable=True)
    probabilities = ordered.softmax(-1)
    keep = (probabilities.cumsum(-1) - probabilities < top_p)
    keep &= probabilities >= min_p * probabilities[..., :1]
    filtered = torch.full_like(scores, -torch.inf)
    filtered.scatter_(-1, indices, ordered.masked_fill(~keep, -torch.inf))
    uniform = torch.rand(scores.shape, dtype=torch.float64, device=device, generator=generator)
    uniform = uniform.clamp(min=torch.finfo(torch.float64).tiny, max=1 - torch.finfo(torch.float64).eps)
    return (filtered - (-uniform.log()).log()).argmax(-1).to(logits.device)


class ConstrainedMaskDecoder:
    """Enforce an allowed-ID set or a grammar callback on each prefix.

    A callback receives a one-dimensional token prefix and returns allowed IDs
    (or a boolean vocabulary mask). Grammar state belongs to that callback.
    """

    def __init__(self, allowed_tokens: Sequence[int] | Callable[[Tensor], Any]):
        self.allowed_tokens = allowed_tokens

    def mask_logits(self, logits: Tensor, prefix: Tensor | None = None) -> Tensor:
        if logits.ndim not in (1, 2):
            raise ValueError('Expected [vocab] or [batch, vocab] logits')
        rows = logits.unsqueeze(0) if logits.ndim == 1 else logits
        masks = []
        for i in range(rows.shape[0]):
            if callable(self.allowed_tokens):
                if prefix is None:
                    raise ValueError('Grammar callbacks require a token prefix')
                allowed = self.allowed_tokens(prefix if prefix.ndim == 1 else prefix[i])
            else:
                allowed = self.allowed_tokens
            allowed = torch.as_tensor(allowed, device=logits.device)
            mask = torch.zeros(rows.shape[-1], device=logits.device, dtype=torch.bool)
            if allowed.dtype == torch.bool:
                if allowed.shape != mask.shape:
                    raise ValueError('Boolean grammar mask must match vocabulary')
                mask = allowed
            else:
                ids = allowed.long()
                if ids.ndim != 1 or (ids < 0).any() or (ids >= rows.shape[-1]).any():
                    raise ValueError('Allowed IDs must be a vector inside the vocabulary')
                mask[ids] = True
            if not mask.any():
                raise ValueError('Grammar permits no tokens')
            masks.append(mask)
        result = rows.masked_fill(~torch.stack(masks), -torch.inf)
        return result.squeeze(0) if logits.ndim == 1 else result

    def sample(self, logits: Tensor, prefix: Tensor | None = None, **kwargs: Any) -> Tensor:
        return sample_deterministic_fp64(self.mask_logits(logits, prefix), **kwargs)

    __call__ = mask_logits


def mtp_speculative_verify(draft_tokens: Tensor, target_logits_per_pos: Tensor) -> int | Tensor:
    """Accepted greedy prefix length; logits MUST predict the aligned draft token.

    Returns an int for [T] drafts, or a tensor for batched [..., T] drafts.
    Target logits must have been computed conditioned on preceding draft tokens.
    """
    if draft_tokens.ndim < 1 or target_logits_per_pos.shape[:-1] != draft_tokens.shape:
        raise ValueError('Expected drafts [..., T] and aligned target logits [..., T, V]')
    matches = draft_tokens.eq(target_logits_per_pos.argmax(-1))
    accepted = matches.long().cumprod(-1).sum(-1)
    return int(accepted) if accepted.ndim == 0 else accepted


class LatentReasoningController:
    """Continuous hidden-state thoughts followed by ordinary token decoding.

    Requires memory-free models and excludes shift1_fbt, whose custom forward
    cannot be represented by the shared stack entry point. No learned reasoning
    benefit is implied for a model that has not been trained with latent steps.
    """

    def __init__(self, model: ModularLM, thought_steps: int = 2):
        if thought_steps < 0:
            raise ValueError('thought_steps must be nonnegative')
        if model.config.memory_aug != 'none' or model.config.loop_mode == 'shift1_fbt':
            raise ValueError('Latent steps require memory-free models without shift1_fbt')
        if model.config.ffn in ('moe', 'latent_moe') and model.config.moe_balance == 'hash':
            raise ValueError('Hash-routed experts require discrete IDs for latent tokens')
        self.model, self.thought_steps = model, thought_steps

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError('Expected nonempty [batch, sequence] prompt')
        ids = input_ids
        embedded = self.model.token_embedding(ids)
        result = self.model._stack(embedded, ids, None, None, False)
        thoughts = []
        for _ in range(self.thought_steps):
            thought = result['hidden'][:, -1:]
            thoughts.append(thought)
            embedded = torch.cat((embedded, thought), dim=1)
            ids = torch.cat((ids, torch.zeros_like(ids[:, :1])), dim=1)
            result = self.model._stack(embedded, ids, None, None, False)
        return {'logits': self.model._logits(result['hidden'], ids), 'embeddings': embedded,
                'latent_ids': ids, 'thoughts': torch.cat(thoughts, 1) if thoughts else embedded[:, :0]}

    @torch.no_grad()
    def generate(self, input_ids: Tensor, max_new_tokens: int = 8, **sampling: Any) -> Tensor:
        if max_new_tokens < 0:
            raise ValueError('max_new_tokens must be nonnegative')
        training = self.model.training
        self.model.eval()
        try:
            state = self.forward(input_ids)
            embedded, ids, logits = state['embeddings'], state['latent_ids'], state['logits']
            generated = []
            for i in range(max_new_tokens):
                token = sample_deterministic_fp64(logits[:, -1], **sampling).unsqueeze(1)
                generated.append(token)
                if i + 1 < max_new_tokens:
                    embedded = torch.cat((embedded, self.model.token_embedding(token)), 1)
                    ids = torch.cat((ids, token), 1)
                    result = self.model._stack(embedded, ids, None, None, False)
                    logits = self.model._logits(result['hidden'], ids)
            return torch.cat([input_ids, *generated], 1)
        finally:
            self.model.train(training)

    def best_of_n(self, input_ids: Tensor, n: int, score_fn: Callable[[Tensor], float], **kwargs: Any) -> Tensor:
        if n < 1:
            raise ValueError('n must be positive')
        candidates = [self.generate(input_ids, **kwargs) for _ in range(n)]
        return max(candidates, key=score_fn)

    def majority_vote(self, input_ids: Tensor, n: int,
                      answer_fn: Callable[[Tensor], Hashable] | None = None, **kwargs: Any) -> Tensor:
        if n < 1 or input_ids.shape[0] != 1:
            raise ValueError('Majority voting requires n >= 1 and one prompt')
        candidates = [self.generate(input_ids, **kwargs) for _ in range(n)]
        key = answer_fn or (lambda sequence: tuple(sequence[0, input_ids.shape[1]:].tolist()))
        answers = [key(candidate) for candidate in candidates]
        winner = Counter(answers).most_common(1)[0][0]
        return candidates[answers.index(winner)]


@torch.no_grad()
def stochastic_speculative_verify(draft_tokens, draft_probs, target_probs, generator=None):
    """Verify one [T] draft using aligned [T,V] distributions (Leviathan 2023).

    Target may have T+1 rows to emit a bonus token after full acceptance.
    Returns tokens, accepted_prefix_length, and whether a replacement was drawn.
    """
    if draft_tokens.ndim != 1 or draft_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError('draft_tokens must be an integer [T] tensor')
    n = draft_tokens.numel()
    if (draft_probs.ndim != 2 or target_probs.ndim != 2 or
            draft_probs.shape[0] != n or target_probs.shape[0] not in (n, n + 1) or
            draft_probs.shape[1] != target_probs.shape[1] or draft_probs.shape[1] == 0):
        raise ValueError('Expected draft [T,V] and target [T or T+1,V] probabilities')
    if draft_probs.device != target_probs.device or draft_tokens.device != target_probs.device:
        raise ValueError('All inputs must share a device')
    for probs in (draft_probs, target_probs):
        if not torch.isfinite(probs).all() or (probs < 0).any() or not torch.allclose(probs.sum(-1), torch.ones_like(probs.sum(-1)), atol=1e-5, rtol=1e-5):
            raise ValueError('Probability rows must be finite, nonnegative and normalized')
    if (draft_tokens < 0).any() or (draft_tokens >= draft_probs.shape[-1]).any():
        raise ValueError('Draft token outside vocabulary')
    for i in range(n):
        token = draft_tokens[i]
        q, p = draft_probs[i, token], target_probs[i, token]
        if q <= 0:
            raise ValueError('A sampled draft token must have positive draft probability')
        if torch.rand((), device=p.device, generator=generator) >= (p / q).clamp(max=1):
            residual = (target_probs[i].double() - draft_probs[i].double()).clamp_min(0)
            replacement = torch.multinomial(residual / residual.sum(), 1, generator=generator)
            return {'tokens': torch.cat((draft_tokens[:i], replacement)),
                    'accepted_prefix_length': i, 'rejected': True}
    output = draft_tokens.clone()
    if target_probs.shape[0] == n + 1:
        output = torch.cat((output, torch.multinomial(target_probs[-1], 1, generator=generator)))
    return {'tokens': output, 'accepted_prefix_length': n, 'rejected': False}


@torch.no_grad()
def jacobi_parallel_decode(model, prompt_ids, max_new_tokens=8, max_iters=8):
    """Synchronous Jacobi proposals, with exact greedy completion if unconverged.

    Requires a deterministic causal model. Counts all recomputed input tokens,
    including the serial completion needed when the iteration budget is short.
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[1] < 1 or max_new_tokens < 0 or max_iters < 0:
        raise ValueError('Require a nonempty [B,T] prompt and nonnegative budgets')
    was_training = model.training
    model.eval()
    tokens = torch.cat((prompt_ids, prompt_ids[:, -1:].expand(-1, max_new_tokens)), 1)
    length, count, iterations, certified = prompt_ids.shape[1], 0, 0, 0
    try:
        for _ in range(min(max_iters, max_new_tokens)):
            inputs = tokens[:, :-1]
            result = model(inputs)
            logits = result['logits'] if isinstance(result, dict) else result
            proposed = logits[:, length - 1:].argmax(-1)
            count += inputs.numel()
            iterations += 1
            unchanged = torch.equal(tokens[:, length:], proposed)
            tokens[:, length:] = proposed
            certified += 1
            if unchanged:
                certified = max_new_tokens
                break
        # Each synchronous causal sweep certifies at least one further token.
        for i in range(certified, max_new_tokens):
            inputs = tokens[:, :length + i]
            result = model(inputs)
            logits = result['logits'] if isinstance(result, dict) else result
            tokens[:, length + i] = logits[:, -1].argmax(-1)
            count += inputs.numel()
        return {'tokens': tokens, 'iterations': iterations,
                'recomputed_tokens': count, 'serial_completion_tokens': max_new_tokens - certified}
    finally:
        model.train(was_training)


@torch.no_grad()
def streamed_gumbel_argmax(hidden, weight, tile_v=64, generator=None):
    """Vocab-tiled FP32 projection with RNG indexed in vocabulary-major order.

    One RNG draw per vocabulary index makes noise independent of tile_v. This
    reference avoids a full logits/noise tensor; it does not claim fused speed.
    """
    if hidden.ndim < 1 or weight.ndim != 2 or hidden.shape[-1] != weight.shape[1] or weight.shape[0] < 1 or tile_v < 1:
        raise ValueError('Require hidden[...,D], weight[V,D], V>0 and tile_v>0')
    if hidden.device != weight.device or not torch.isfinite(hidden).all() or not torch.isfinite(weight).all():
        raise ValueError('Inputs must be finite and share a device')
    best = torch.full(hidden.shape[:-1], -torch.inf, device=hidden.device)
    ids = torch.zeros(hidden.shape[:-1], dtype=torch.long, device=hidden.device)
    for start in range(0, weight.shape[0], tile_v):
        # Fixed reduction order also prevents tile-dependent GEMM rounding.
        logits = batch_invariant_linear_reduce(hidden.float(), weight[start:start + tile_v].float())
        for j in range(logits.shape[-1]):
            u = torch.rand(hidden.shape[:-1], device=hidden.device, generator=generator)
            u = u.clamp(torch.finfo(u.dtype).tiny, 1 - torch.finfo(u.dtype).eps)
            score = logits[..., j] - (-u.log()).log()
            better = score > best
            best = torch.where(better, score, best)
            ids = torch.where(better, start + j, ids)
    return ids
