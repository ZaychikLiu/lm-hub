"""Tiny CPU RLVR experiment and scoped exact MoE routing replay.

The demo verifies binary parity of three input bits. It trains a real ModularLM
from sampled completions, with no supervised warm start. Reported metrics are
illustrations on this finite task, not architecture benchmark claims.
"""
from __future__ import annotations

from contextlib import contextmanager
import torch
from torch import Tensor
from torch.overrides import TorchFunctionMode

from ..models.config import LMConfig
from ..models.registry import build_model
from ..models.macro.moe import MoEFFN
from .algorithms import (grpo_loss, dapo_loss, reinforce_pp_loss, rloo_loss,
                         maxrl_pass_at_k_loss, tis_mis_correction, gspo_loss, cispo_loss,
                         sapo_loss, reinforce_zero_loss, vimco_loss)


class _RouteMode(TorchFunctionMode):
    def __init__(self, buffer, key, replay):
        self.buffer, self.key, self.replay = buffer, key, replay

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func.__name__ == 'topk':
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

    def clear(self):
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
                if module.config.moe_balance not in ('aux_loss', 'aux_free', 'quantile'):
                    raise ValueError('router replay requires token-choice top-k routing')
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
                  mismatch_noise=0.0, use_tis=True, seed=42) -> dict:
    """On-policy parity RL with an explicitly perturbed rollout distribution.

    pass@k is the fraction of prompt groups with at least one correct sample;
    pass^k is the fraction where ALL k samples are correct. Importance ratios
    use normalized probabilities from the actual perturbed sampling engine.
    """
    losses = {'grpo': grpo_loss, 'dapo': dapo_loss,
              'reinforce_pp': reinforce_pp_loss, 'rloo': rloo_loss,
              'maxrl': maxrl_pass_at_k_loss, 'gspo': gspo_loss,
              'cispo': cispo_loss, 'sapo': sapo_loss,
              'reinforce_zero': reinforce_zero_loss, 'vimco': vimco_loss}
    if algorithm not in losses or steps < 1 or group_size < 2 or mismatch_noise < 0:
        raise ValueError('invalid algorithm, steps, group_size, or mismatch_noise')
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            config = LMConfig(vocab_size=4, seq_len=8, d_model=16, n_layers=1,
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
            curves = {k: [] for k in ('reward', 'entropy', 'kl', 'pass@k', 'pass^k', 'max_is_ratio', 'loss')}
            for _ in range(steps):
                bits = torch.randint(0, 2, (8, 3), generator=generator)
                prompts = torch.cat((bits, torch.full((8, 1), 2)), -1)
                expanded = prompts.repeat_interleave(group_size, 0)
                truth = bits.sum(-1).remainder(2).repeat_interleave(group_size)
                with torch.no_grad():
                    train_logits = model(expanded)['logits'][:, -1, :2].float()
                    behavior_logits = train_logits + mismatch_noise * torch.randn(train_logits.shape, generator=generator)
                    infer_all = behavior_logits.log_softmax(-1)
                    sampled = torch.multinomial(infer_all.exp(), 1, generator=generator)
                    old_all = train_logits.log_softmax(-1)
                    old = old_all.gather(-1, sampled).reshape(8, group_size, 1)
                    infer = infer_all.gather(-1, sampled).reshape_as(old)
                    ref_all = reference(expanded)['logits'][:, -1, :2].float().log_softmax(-1)
                    ref = ref_all.gather(-1, sampled).reshape_as(old)
                    rewards = sampled.squeeze(-1).eq(truth).float().reshape(8, group_size)
                cur_all = model(expanded)['logits'][:, -1, :2].float().log_softmax(-1)
                cur = cur_all.gather(-1, sampled).reshape_as(old)
                mask = torch.ones_like(cur)
                correction = tis_mis_correction(old, infer, mask, mask) if use_tis else None
                if algorithm == 'maxrl':
                    effective_mask = mask if correction is None else correction
                    loss = maxrl_pass_at_k_loss(cur, rewards, effective_mask)
                elif algorithm == 'reinforce_zero':
                    # Exact token IS already corrects the actual sampling policy.
                    loss = reinforce_zero_loss(cur, infer, ref, rewards, mask)
                elif algorithm == 'vimco':
                    # A reward-tilted unnormalized target exp(reward); the live
                    # proposal includes the same fixed perturbation used to sample.
                    proposal = (cur_all + (behavior_logits-train_logits)).log_softmax(-1)
                    sample_logp = proposal.gather(-1, sampled).reshape(8, group_size)
                    loss = vimco_loss(rewards-sample_logp, sample_logp)
                else:
                    loss = losses[algorithm](cur, old, ref, rewards, mask, correction=correction)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                with torch.no_grad():
                    entropy = -(cur_all.exp()*cur_all).sum(-1).mean()
                    kl = (cur_all.exp()*(cur_all-ref_all)).sum(-1).mean()
                    stats = (rewards.mean(), entropy, kl, rewards.bool().any(-1).float().mean(),
                             rewards.bool().all(-1).float().mean(), (old-infer).exp().max(), loss)
                    for key, value in zip(curves, stats):
                        curves[key].append(float(value.detach()))
            return {'algorithm': algorithm, 'task': 'three_bit_parity', 'seed': seed,
                    'group_size': group_size, 'use_tis': use_tis, 'mismatch_noise': mismatch_noise,
                    'curves': curves, 'reward_curve': curves['reward'],
                    'config_fingerprint': config.fingerprint,
                    'note': 'CPU mechanism demo; no claim of benchmark superiority.'}
    finally:
        torch.set_num_threads(threads)
