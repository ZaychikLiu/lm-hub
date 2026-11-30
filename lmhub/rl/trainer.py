"""Tiny CPU RLVR experiment and scoped exact MoE routing replay.

The demo verifies binary parity of three input bits. It trains a real ModularLM
from sampled completions, with no supervised warm start. Reported metrics are
illustrations on this finite task, not architecture benchmark claims.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import torch
from torch import Tensor
from torch.overrides import TorchFunctionMode

from ..models.config import LMConfig
from ..models.registry import build_model
from ..models.macro.moe import MoEFFN
from .algorithms import (grpo_loss, dapo_loss, reinforce_pp_loss, rloo_loss,
                         maxrl_pass_at_k_loss, tis_mis_correction, gspo_loss, cispo_loss,
                         sapo_loss, reinforce_zero_loss, vimco_loss, dr_grpo_loss, gmpo_loss,
                         length_penalty_reward)


class _RouteMode(TorchFunctionMode):
    def __init__(self, buffer, key, replay):
        self.buffer, self.key, self.replay = buffer, key, replay

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (func.__name__ == 'topk' and args
                and args[0].ndim == 2
                and args[0].shape[-1] == self.buffer.expert_counts[self.key]):
            scores = args[0]
            dim = args[2] if len(args) > 2 else kwargs.get('dim', -1)
            if dim not in (-1, scores.ndim-1):
                raise ValueError('router replay supports top-k on the expert axis only')
            if self.replay:
                indices = self.buffer.replay(self.key, device=scores.device)
                k = args[1] if len(args)>1 else kwargs['k']
                if indices.shape != (*scores.shape[:-1], k):
                    raise ValueError('replayed expert indices do not match this token batch')
                return torch.return_types.topk((scores.gather(-1, indices), indices))
            result = func(*args, **kwargs)
            self.buffer.store(self.key, result.indices)
            return result
        return func(*args, **kwargs)


class RouterReplayBuffer:
    """Record/replay top-k selections while preserving live router weights.

    Use ``with buffer.capture(model): model(ids)`` followed by
    ``with buffer.apply(model): model(ids)``. Each context temporarily wraps only
    MoEFFN forwards and restores them even on failure. Contexts MUST NOT overlap
    across threads on the same model. Hash routing is deterministic and skipped.
    """
    def __init__(self):
        self.routes: dict[str, list[Tensor]] = {}
        self.positions: dict[str, int] = {}
        self.expert_counts: dict[str, int] = {}

    def clear(self):
        self.expert_counts.clear()
        self.routes.clear()
        self.positions.clear()

    def store(self, key: str, indices: Tensor):
        if indices.dtype != torch.long:
            raise ValueError('expert indices must be int64')
        self.routes.setdefault(key, []).append(indices.detach().cpu().clone())

    def replay(self, key: str, *, device=None) -> Tensor:
        position = self.positions.get(key, 0)
        if key not in self.routes or position >= len(self.routes[key]):
            raise ValueError(f'no recorded routing for {key} invocation {position}')
        self.positions[key] = position+1
        return self.routes[key][position].to(device=device).clone()

    @contextmanager
    def _context(self, model, replay):
        if replay:
            self.positions.clear()
        else:
            self.clear()
        originals = []
        try:
            for name, module in model.named_modules():
                if not isinstance(module, MoEFFN) or module.config.moe_balance == 'hash':
                    continue
                if module.config.moe_balance not in ('aux_loss', 'aux_free', 'quantile', 'mqb'):
                    raise ValueError('router replay requires token-choice top-k routing')
                self.expert_counts[name] = module.num_experts
                original = module.forward
                had_local = 'forward' in module.__dict__
                originals.append((module, original, had_local))
                def wrapped(*args, _name=name, _original=original, **kwargs):
                    with _RouteMode(self, _name, replay):
                        return _original(*args, **kwargs)
                module.forward = wrapped
            yield self
            if replay and any(self.positions.get(k, 0) != len(v) for k, v in self.routes.items()):
                raise ValueError('training forward did not consume every recorded route')
        finally:
            for module, original, had_local in originals:
                if had_local:
                    module.forward = original
                else:
                    del module.forward

    def capture(self, model):
        return self._context(model, False)

    def apply(self, model):
        return self._context(model, True)


def run_rlvr_demo(algorithm='grpo', steps=16, group_size=4,
                  mismatch_noise=0.0, use_tis=True, seed=42, *,
                  completion_tokens=1, inner_updates=1, kl_coef=None,
                  dynamic_sampling=False, length_penalty=0.0) -> dict:
    """On-policy parity RL with an explicitly perturbed rollout distribution.

    pass@k is the fraction of prompt groups with at least one correct sample;
    pass^k is the fraction where ALL k samples are correct. Importance ratios
    use normalized probabilities from the actual perturbed sampling engine.
    """
    losses = {'grpo': grpo_loss, 'dapo': dapo_loss,
              'reinforce_pp': reinforce_pp_loss, 'rloo': rloo_loss,
              'maxrl': maxrl_pass_at_k_loss, 'gspo': gspo_loss,
              'cispo': cispo_loss, 'sapo': sapo_loss,
              'reinforce_zero': reinforce_zero_loss, 'vimco': vimco_loss,
              'dr_grpo': dr_grpo_loss, 'gmpo': gmpo_loss}
    if (algorithm not in losses or steps < 1 or group_size < 2 or mismatch_noise < 0
            or completion_tokens < 1 or inner_updates < 1
            or not math.isfinite(length_penalty) or length_penalty < 0
            or (kl_coef is not None and kl_coef < 0)):
        raise ValueError('invalid algorithm, steps, group_size, or mismatch_noise')
    use_tis = bool(use_tis and algorithm != 'reinforce_zero')
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            config = LMConfig(vocab_size=4, seq_len=max(8, 4+completion_tokens), d_model=16, n_layers=1,
                              n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32,
                              tie_embeddings=False)
            model = build_model(config)
            # Frozen configuration metadata can contain non-pickleable mappings.
            with torch.random.fork_rng(devices=[]):
                reference = build_model(config)
            reference.load_state_dict(model.state_dict())
            reference.eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
            generator = torch.Generator().manual_seed(seed+1)
            curves = {k: [] for k in ('reward', 'entropy', 'kl', 'pass@k', 'pass^k', 'max_is_ratio', 'loss', 'max_policy_ratio_deviation', 'token_clip_fraction', 'sequence_clip_fraction')}
            for _ in range(steps):
                bits = torch.randint(0, 2, (8, 3), generator=generator)
                prompts = torch.cat((bits, torch.full((8, 1), 2)), -1)
                expanded = prompts.repeat_interleave(group_size, 0)
                truth = bits.sum(-1).remainder(2).repeat_interleave(group_size)
                with torch.no_grad():
                    sequence = expanded
                    samples, old_logs, infer_logs, perturbations = [], [], [], []
                    for token in range(completion_tokens):
                        train_logits = model(sequence)['logits'][:, -1, :2].float()
                        noise = mismatch_noise * torch.randn(train_logits.shape, generator=generator)
                        infer_all = (train_logits+noise).log_softmax(-1)
                        sampled = torch.multinomial(infer_all.exp(), 1, generator=generator)
                        samples.append(sampled)
                        old_logs.append(train_logits.log_softmax(-1).gather(-1, sampled))
                        infer_logs.append(infer_all.gather(-1, sampled))
                        perturbations.append(noise)
                        sequence = torch.cat((sequence, sampled), -1)
                    sampled = torch.cat(samples, -1)
                    old = torch.cat(old_logs, -1).reshape(8, group_size, completion_tokens)
                    infer = torch.cat(infer_logs, -1).reshape_as(old)
                    noise = torch.stack(perturbations, 1)
                    ref_all = reference(sequence[:, :-1])['logits'][:, 3:, :2].float().log_softmax(-1)
                    ref = ref_all.gather(-1, sampled.unsqueeze(-1)).reshape_as(old)
                    rewards = sampled[:, -1].eq(truth).float().reshape(8, group_size)
                mask = torch.ones_like(old)
                objective_rewards = length_penalty_reward(rewards, mask.sum(-1), penalty=length_penalty)
                if dynamic_sampling and algorithm == 'dapo':
                    # A zero mask excludes tied groups without changing rollout metrics.
                    mask = mask * (rewards.var(-1, unbiased=False) > 0)[:, None, None]
                correction = tis_mis_correction(old, infer, mask, mask) if use_tis else None
                deviations, token_clips, sequence_clips = [], [], []
                for update in range(inner_updates):
                    cur_all = model(sequence[:, :-1])['logits'][:, 3:, :2].float().log_softmax(-1)
                    cur = cur_all.gather(-1, sampled.unsqueeze(-1)).reshape_as(old)
                    kwargs = {} if kl_coef is None else {'kl_coef': kl_coef}
                    if algorithm == 'maxrl':
                        loss = maxrl_pass_at_k_loss(cur, objective_rewards, mask if correction is None else correction)
                    elif algorithm == 'reinforce_zero':
                        loss = reinforce_zero_loss(cur, infer, ref, objective_rewards, mask, **kwargs)
                    elif algorithm == 'vimco':
                        proposal = (cur_all + noise).log_softmax(-1)
                        sample_logp = proposal.gather(-1, sampled.unsqueeze(-1)).reshape_as(old).sum(-1)
                        loss = vimco_loss(objective_rewards-sample_logp, sample_logp)
                    else:
                        loss = losses[algorithm](cur, old, ref, objective_rewards, mask, correction=correction, **kwargs)
                    with torch.no_grad():
                        ratios = (cur-old).exp()
                        sequence_ratio = (cur-old).mean(-1).exp()
                        deviations.append((ratios-1).abs().max())
                        token_upper = 1.28 if algorithm in ('cispo', 'dapo') else 1.2
                        token_lower = .8
                        if algorithm == 'gmpo':
                            token_lower, token_upper = math.exp(-.4), math.exp(.4)
                        token_clips.append(((ratios < token_lower) | (ratios > token_upper)).float().mean())
                        sequence_clips.append(((sequence_ratio < .8) | (sequence_ratio > 1.2)).float().mean())
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if mask.bool().any():
                        optimizer.step()
                with torch.no_grad():
                    entropy = -(cur_all.exp()*cur_all).sum(-1).mean()
                    kl = (cur_all.exp()*(cur_all-ref_all)).sum(-1).mean()
                    stats = (rewards.mean(), entropy, kl, rewards.bool().any(-1).float().mean(),
                             rewards.bool().all(-1).float().mean(), (old-infer).exp().max(), loss,
                             torch.stack(deviations).max(), torch.stack(token_clips).max(),
                             torch.stack(sequence_clips).max())
                    for key, value in zip(curves, stats):
                        curves[key].append(float(value.detach()))
            return {'algorithm': algorithm, 'task': 'three_bit_parity', 'seed': seed,
                    'group_size': group_size, 'completion_tokens': completion_tokens,
                    'inner_updates': inner_updates, 'kl_coef': kl_coef, 'use_tis': use_tis, 'mismatch_noise': mismatch_noise,
                    'dynamic_sampling': dynamic_sampling, 'length_penalty': length_penalty,
                    'curves': curves, 'reward_curve': curves['reward'],
                    'config_fingerprint': config.fingerprint,
                    'note': 'CPU mechanism demo; no claim of benchmark superiority.'}
    finally:
        torch.set_num_threads(threads)
