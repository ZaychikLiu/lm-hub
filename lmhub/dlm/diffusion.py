"""Portable masked/block diffusion mechanisms using ModularLM parameters.

References: arxiv.org/abs/2503.09573 and arxiv.org/abs/2511.08923.
These are CPU mechanism demonstrations, not Fast-dLLM/TiDAR fused serving
implementations. The multi-epoch toy study is not a calibrated architecture
benchmark: ELBO and AR NLL differ, and block training uses extra forwards.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..models.config import LMConfig
from ..models.registry import build_model
from ..models.lm import _is_fake
from ..models.mixers.attention import StandardAttentionMixer, _expand_heads


class _DiffusionAttention(StandardAttentionMixer):
    def __init__(self, config, layer_idx, mixer_type, pe_type, block_size=None):
        super().__init__(config, layer_idx, mixer_type, pe_type)
        self.block_size = block_size

    def _attend(self, x, q, k, v):
        k, v = _expand_heads(k, self.n_heads), _expand_heads(v, self.n_heads)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(self.head_dim)
            if self.config.logit_softcap > 0:
                cap = self.config.logit_softcap
                scores = cap * torch.tanh(scores / cap)
            if self.block_size is not None:
                pos = torch.arange(x.shape[1], device=x.device) // self.block_size
                scores = scores.masked_fill(pos[None, :] > pos[:, None], -torch.inf)
            probs = scores.softmax(-1)
            out = F.dropout(probs, self.config.dropout, self.training) @ v.float()
        return out.to(x.dtype)


class MaskedDiffusionLM(nn.Module):
    """Absorbing-mask process with p(mask|t)=t and 1/t weighted token ELBO.

    ``forward(ids, targets=None)`` denoises supplied tokens; with targets it
    computes loss ONLY at supplied masks. ``loss(clean)`` samples corruption.
    Dense MHA/GQA/MQA with RoPE/NoPE are supported; causal-only mixers fail fast.
    """
    def __init__(self, config: LMConfig, mask_token_id: int):
        super().__init__()
        if not 0 <= mask_token_id < config.vocab_size:
            raise ValueError("mask_token_id must be in vocabulary")
        if any(m not in ('gqa', 'mha', 'mqa') for m in config.resolved_layer_mixers()):
            raise ValueError("Diffusion requires dense gqa/mha/mqa attention")
        if config.use_softdelta or config.use_xsa or config.learnable_sink:
            raise ValueError("Diffusion attention does not support causal attention modifiers")
        if config.memory_aug != 'none' or config.loop_mode == 'shift1_fbt':
            raise ValueError("Diffusion does not support causal memory/feedback")
        self.config, self.mask_token_id = config, mask_token_id
        self.model = build_model(config)
        for block in self.model.blocks:
            old = block.mixer
            if old.pe_type == 'alibi':
                raise ValueError("Diffusion requires RoPE or NoPE, not causal ALiBi")
            new = _DiffusionAttention(config, old.layer_idx, old.mixer_type, old.pe_type,
                                      getattr(self, 'block_size', None))
            new.load_state_dict(old.state_dict())
            block.mixer = new

    def forward(self, input_ids: Tensor, targets: Tensor | None = None, *, t=1.0):
        result = self.model(input_ids)
        if targets is not None:
            time = torch.as_tensor(t, device=input_ids.device, dtype=torch.float32)
            if time.ndim == 1:
                time = time[:, None]
            if not _is_fake(time) and bool(((time <= 0) | (time > 1)).any()):
                raise ValueError("t must lie in (0, 1]")
            valid = targets.ne(-100)
            masked = input_ids.eq(self.mask_token_id) & valid
            ce = F.cross_entropy(result['logits'].float().transpose(1, 2), targets,
                                 reduction='none')
            loss = (ce * masked / time.clamp_min(1e-6)).sum() / valid.sum().clamp_min(1)
            result.update(loss=loss + result['aux_loss'], ce_loss=loss, mask=masked)
        return result

    def corrupt(self, clean: Tensor, t=None, *, generator=None):
        if t is None:
            t = 1 - torch.rand((clean.shape[0], 1), device=clean.device, generator=generator)
        time = torch.as_tensor(t, device=clean.device, dtype=torch.float32)
        if time.ndim == 1:
            time = time[:, None]
        if not _is_fake(time) and bool(((time <= 0) | (time > 1)).any()):
            raise ValueError("t must lie in (0, 1]")
        mask = torch.rand(clean.shape, device=clean.device, generator=generator) < time
        mask &= clean.ne(-100)
        return clean.masked_fill(mask | clean.eq(-100), self.mask_token_id), time

    def loss(self, clean: Tensor, t=None, *, generator=None):
        noisy, time = self.corrupt(clean, t, generator=generator)
        return self(noisy, clean, t=time)['loss']

    @torch.no_grad()
    def sample(self, shape=None, *, input_ids=None, steps=8, temperature=1.0, generator=None):
        """Keep prompt tokens fixed; progressively retain most confident proposals."""
        if steps < 1 or temperature <= 0:
            raise ValueError("steps and temperature must be positive")
        if input_ids is None:
            if shape is None:
                raise ValueError("provide shape=(batch,length) or masked input_ids")
            input_ids = torch.full(shape, self.mask_token_id, dtype=torch.long,
                                   device=next(self.parameters()).device)
        tokens = input_ids.clone()
        editable = tokens.eq(self.mask_token_id)
        initial_count = editable.sum(-1)
        was_training = self.training
        self.eval()
        try:
            for step in range(steps):
                logits = self(tokens)['logits'].float() / temperature
                logits[..., self.mask_token_id] = -torch.inf
                probs = logits.softmax(-1)
                proposed = torch.multinomial(probs.flatten(0, 1), 1, generator=generator).reshape_as(tokens)
                confidence = probs.gather(-1, proposed[..., None]).squeeze(-1)
                tokens = torch.where(editable, proposed, tokens)
                confidence = confidence.masked_fill(~editable, torch.inf)
                ranks = confidence.argsort(-1).argsort(-1)
                remaining = (initial_count.float() * (1 - (step + 1) / steps)).floor().long()
                remask = (ranks < remaining[:, None]) & editable
                tokens.masked_fill_(remask, self.mask_token_id)
            return tokens
        finally:
            self.train(was_training)


class BlockDiffusionLM(MaskedDiffusionLM):
    """Clean causal prefix plus bidirectional diffusion in the current block."""
    def __init__(self, config: LMConfig, block_size: int = 8, mask_token_id: int = 0):
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        super().__init__(config, mask_token_id)

    def loss(self, clean, t=None, *, generator=None):
        total = next(self.parameters()).new_zeros((), dtype=torch.float32)
        count = clean.ne(-100).sum().clamp_min(1)
        for start in range(0, clean.shape[1], self.block_size):
            end = min(start + self.block_size, clean.shape[1])
            noisy, time = self.corrupt(clean[:, start:end], t, generator=generator)
            ids = torch.cat((clean[:, :start].masked_fill(clean[:, :start].eq(-100), self.mask_token_id), noisy), 1)
            targets = clean[:, :end].clone()
            targets[:, :start] = -100
            total = total + self(ids, targets, t=time)['loss'] * targets.ne(-100).sum() / count
        return total

    @torch.no_grad()
    def sample(self, shape=None, *, input_ids=None, **kwargs):
        if input_ids is None:
            if shape is None:
                raise ValueError("provide shape or input_ids")
            input_ids = torch.full(shape, self.mask_token_id, dtype=torch.long,
                                   device=next(self.parameters()).device)
        tokens = input_ids.clone()
        for start in range(0, tokens.shape[1], self.block_size):
            end = min(start + self.block_size, tokens.shape[1])
            tokens[:, :end] = super().sample(input_ids=tokens[:, :end], **kwargs)
        return tokens


class TiDARDrafter:
    """Diffusion drafting with exact greedy AR verification (two model passes).

    This is a reference composition, not TiDAR's jointly trained single-pass
    structured-mask architecture. Stochastic speculative acceptance is not used.
    """
    def __init__(self, drafter: MaskedDiffusionLM, target):
        self.drafter, self.target = drafter, target

    @torch.no_grad()
    def draft_and_verify(self, prefix: Tensor, num_tokens=4, steps=2):
        if prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] < 1 or num_tokens < 1:
            raise ValueError("requires one nonempty prefix and num_tokens >= 1")
        modes = self.drafter.training, self.target.training
        self.drafter.eval()
        self.target.eval()
        try:
            masked = torch.cat((prefix, prefix.new_full((1, num_tokens), self.drafter.mask_token_id)), 1)
            draft = self.drafter.sample(input_ids=masked, steps=steps)[:, prefix.shape[1]:]
            logits = self.target(torch.cat((prefix, draft), 1))['logits']
            predictions = logits[:, prefix.shape[1] - 1:prefix.shape[1] + num_tokens].argmax(-1)
            accepted = int((draft == predictions[:, :num_tokens]).long().cumprod(-1).sum())
            output = torch.cat((prefix, draft[:, :accepted], predictions[:, accepted:accepted + 1]), 1)
            return {'tokens': output, 'draft_tokens': draft, 'accepted_prefix_length': accepted}
        finally:
            self.drafter.train(modes[0])
            self.target.train(modes[1])


def run_dlm_vs_ar_multiepoch(steps=30, epochs=6, seed=42) -> dict:
    """Same data/order/initial weights; report objectives without asserting a winner.

    Validation diffusion masks/times are held fixed across epochs. AR loss is
    token NLL, diffusion loss is a sampled ELBO upper bound, NOT perplexity.
    """
    if steps < 1 or epochs < 1:
        raise ValueError("steps and epochs must be positive")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            cfg = LMConfig(vocab_size=17, seq_len=12, d_model=32, n_layers=1,
                           n_heads=2, n_kv_heads=2, head_dim=16, d_ff=64, dropout=0.0)
            ar = build_model(cfg)
            mdm, block = MaskedDiffusionLM(cfg, 0), BlockDiffusionLM(cfg, 4, 0)
            mdm.model.load_state_dict(ar.state_dict())
            block.model.load_state_dict(ar.state_dict())
            def dataset(n):
                base = torch.randint(1, 17, (n, 6))
                return torch.cat((base, base.flip(1)), 1)
            train, val = dataset(24), dataset(32)
            models = {'ar': ar, 'mdm': mdm, 'block_diffusion': block}
            opts = {k: torch.optim.AdamW(m.parameters(), lr=0.003) for k, m in models.items()}
            curves = {k: {'train_loss': [], 'val_loss': []} for k in models}
            def objective(name, model, batch, generator=None):
                if name == 'ar':
                    inputs = torch.cat((torch.zeros_like(batch[:, :1]), batch[:, :-1]), 1)
                    return model(inputs, batch)['loss']
                return model.loss(batch, generator=generator)
            order = torch.randint(0, len(train), (epochs, steps, 8))
            for epoch in range(epochs):
                for name, model in models.items():
                    model.train()
                    values = []
                    for idx in order[epoch]:
                        opts[name].zero_grad(set_to_none=True)
                        loss = objective(name, model, train[idx])
                        loss.backward()
                        opts[name].step()
                        values.append(float(loss.detach()))
                    model.eval()
                    with torch.no_grad():
                        evaluation = objective(name, model, val, torch.Generator().manual_seed(seed + 1000))
                    curves[name]['train_loss'].append(sum(values) / steps)
                    curves[name]['val_loss'].append(float(evaluation))
            return {'seed': seed, 'epochs': epochs, 'steps_per_epoch': steps, 'curves': curves,
                    'config_fingerprint': cfg.fingerprint,
                    'interpretation': 'Toy hypothesis probe; AR NLL and diffusion ELBO are different objectives. No calibrated performance claim.',
                    'train_sequences': len(train), 'val_sequences': len(val)}
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def order_mixture_likelihood_comparison(model, seqs):
    """Enumerate all 24 reveal orders for [B,4] masked-model sequences.

    The arithmetic mean of order log-likelihoods is a Jensen lower bound on
    the log probability of the uniform order mixture, not its likelihood.
    Scores use the full model vocabulary, including mask probability; unlike
    sample(), they do not renormalize by suppressing the mask logit.
    """
    import itertools
    if seqs.ndim != 2 or seqs.shape[1] != 4 or not hasattr(model, 'mask_token_id'):
        raise ValueError('Require [B,4] sequences and a model with mask_token_id')
    if seqs.eq(model.mask_token_id).any():
        raise ValueError('Clean sequences cannot contain the mask token')
    orders = list(itertools.permutations(range(4)))
    was_training = model.training
    model.eval()
    try:
        values = []
        for order in orders:
            context = torch.full_like(seqs, model.mask_token_id)
            logp = torch.zeros(seqs.shape[0], device=seqs.device)
            for position in order:
                result = model(context)
                logits = result['logits'] if isinstance(result, dict) else result
                logp += logits[:, position].float().log_softmax(-1).gather(-1, seqs[:, position, None]).squeeze(-1)
                context[:, position] = seqs[:, position]
            values.append(logp)
        scores = torch.stack(values, -1)
        mean = scores.mean(-1)
        mixture = scores.logsumexp(-1) - math.log(len(orders))
        return {'order_log_probs': scores, 'mean_log_p_order': mean,
                'log_mixture_likelihood': mixture, 'jensen_gap': mixture - mean,
                'num_orders': len(orders)}
    finally:
        model.train(was_training)


class UniformCategoricalDiffusionLM(MaskedDiffusionLM):
    """Uniform corruption q_t=alpha_t*delta_x0+(1-alpha_t)/V, alpha_t=1-t.

    Uses the same bidirectional backbone as masked diffusion, but all vocabulary
    entries are ordinary tokens. The training objective is denoising CE, not a
    claimed exact variational bound. Sampling uses the categorical posterior.
    """
    def __init__(self, config: LMConfig):
        super().__init__(config, mask_token_id=0)

    def transition_probs(self, clean, t):
        time = torch.as_tensor(t, dtype=torch.float32, device=clean.device)
        if time.ndim == 1:
            time = time[:, None]
        if not _is_fake(time) and ((time < 0) | (time > 1)).any():
            raise ValueError('t must lie in [0,1]')
        alpha = 1 - time
        return F.one_hot(clean, self.config.vocab_size).float() * alpha[..., None] + time[..., None] / self.config.vocab_size

    def corrupt(self, clean, t=None, *, generator=None):
        if t is None:
            t = torch.rand((clean.shape[0], 1), device=clean.device, generator=generator)
        time = torch.as_tensor(t, device=clean.device, dtype=torch.float32)
        if time.ndim == 1:
            time = time[:, None]
        if not _is_fake(time) and ((time < 0) | (time > 1)).any():
            raise ValueError('t must lie in [0,1]')
        replace = torch.rand(clean.shape, device=clean.device, generator=generator) < time
        noise = torch.randint(self.config.vocab_size, clean.shape, device=clean.device, generator=generator)
        return torch.where(replace | clean.eq(-100), noise, clean), time

    def forward(self, input_ids, targets=None, *, t=1.0):
        result = self.model(input_ids)
        if targets is not None:
            ce = F.cross_entropy(result['logits'].float().transpose(1, 2), targets, reduction='none')
            loss = ce.sum() / targets.ne(-100).sum().clamp_min(1)
            result.update(loss=loss + result['aux_loss'], ce_loss=loss)
        return result

    @torch.no_grad()
    def sample(self, shape=None, *, input_ids=None, steps=8, temperature=1.0, generator=None):
        """Denoise a uniform initial state; supplied input_ids are the noisy state."""
        if steps < 1 or temperature <= 0 or (shape is None and input_ids is None):
            raise ValueError('Provide shape or noisy input_ids, steps>0, temperature>0')
        tokens = (torch.randint(self.config.vocab_size, shape, device=next(self.parameters()).device,
                                generator=generator) if input_ids is None else input_ids.clone())
        was_training = self.training
        self.eval()
        try:
            vocab = self.config.vocab_size
            for step in range(steps):
                alpha_t, alpha_s = step / steps, (step + 1) / steps
                prediction = (self(tokens)['logits'].float() / temperature).softmax(-1)
                indicator = F.one_hot(tokens, vocab).float()
                denom = alpha_t * indicator + (1 - alpha_t) / vocab
                weighted = prediction / denom
                prior = alpha_s * weighted + (1 - alpha_s) / vocab * weighted.sum(-1, keepdim=True)
                ratio = alpha_t / alpha_s
                posterior = prior * (ratio * indicator + (1 - ratio) / vocab)
                posterior /= posterior.sum(-1, keepdim=True)
                tokens = torch.multinomial(posterior.flatten(0, 1), 1, generator=generator).reshape_as(tokens)
            return tokens
        finally:
            self.train(was_training)


@torch.no_grad()
def frechet_profile_decode(model, input_ids, *, delta=0.25, max_steps=None):
    """Commit the largest sorted profile with L_n-(1-c_n)>delta.

    Fast-dLLM++ (arxiv:2606.02955). If no profile is certified, commits one
    argmax token to ensure progress; that fallback is not a joint certificate.
    """
    if not 0 <= delta < 1 or input_ids.ndim != 2:
        raise ValueError('Require delta in [0,1) and input_ids [B,T]')
    budget = input_ids.shape[1] if max_steps is None else max_steps
    if budget < 0:
        raise ValueError('max_steps must be nonnegative')
    tokens = input_ids.clone()
    was_training = model.training
    model.eval()
    try:
        for _ in range(budget):
            editable = tokens.eq(model.mask_token_id)
            if not editable.any():
                break
            logits = model(tokens)['logits'].float().clone()
            logits[..., model.mask_token_id] = -torch.inf
            confidence, proposals = logits.softmax(-1).max(-1)
            for b in range(tokens.shape[0]):
                positions = editable[b].nonzero().flatten()
                if not positions.numel():
                    continue
                c, order = confidence[b, positions].sort(descending=True, stable=True)
                n = torch.arange(1, c.numel() + 1, device=c.device)
                gap = (c.cumsum(0) - (n - 1)).clamp_min(0) - (1 - c)
                valid = n[gap > delta]
                take = int(valid.max()) if valid.numel() else 1
                chosen = positions[order[:take]]
                tokens[b, chosen] = proposals[b, chosen]
        if tokens.eq(model.mask_token_id).any():
            raise RuntimeError('max_steps exhausted before all masked tokens were committed')
        return tokens
    finally:
        model.train(was_training)
