"""Portable outcome-reward policy gradients; final two axes are group and token.

Log probabilities have shape (..., G, T), rewards (..., G), and masks match
log probabilities. Inputs from rollout/reference policies are always detached.
These are reference objectives, not distributed trainer implementations.
"""
from __future__ import annotations

import torch
from torch import Tensor


def _mean(x: Tensor, mask: Tensor, token_average: bool = True) -> Tensor:
    mask = mask.to(x.dtype)
    x = torch.where(mask.bool(), x, torch.zeros_like(x))
    if token_average:
        return (x * mask).sum() / mask.sum().clamp_min(1)
    valid = mask.sum(-1) > 0
    means = (x * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    return (means * valid).sum() / valid.sum().clamp_min(1)


def group_advantages(rewards: Tensor, norm_mode: str = 'group_std') -> Tensor:
    rewards = rewards.detach().float()
    advantage = rewards - rewards.mean(-1, keepdim=True)
    if norm_mode == 'group_std':
        advantage = advantage / rewards.std(-1, unbiased=False, keepdim=True).clamp_min(1e-8)
    elif norm_mode == 'batch_std':
        advantage = advantage / rewards.std(unbiased=False).clamp_min(1e-8)
    elif norm_mode not in ('none', 'group_mean'):
        raise ValueError('norm_mode must be group_std, batch_std, or none')
    return advantage


def _policy_loss(cur, old, ref, advantage, mask, low, high, kl_coef, token_average, correction=None):
    if cur.shape != mask.shape or old.shape != cur.shape or ref.shape != cur.shape:
        raise ValueError('log probabilities and mask must have identical shapes')
    valid = mask.bool()
    cur = torch.where(valid, cur.float(), 0)
    old = torch.where(valid, old.detach().float(), 0)
    ref = torch.where(valid, ref.detach().float(), 0)
    ratio = (cur - old).clamp(-60, 60).exp()
    advantage = advantage.detach()
    if advantage.ndim == cur.ndim - 1:
        advantage = advantage.unsqueeze(-1)
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1-low, 1+high) * advantage)
    if correction is not None:
        surrogate = surrogate * correction.detach()
    delta = ref - cur
    kl = delta.clamp(-60, 60).expm1() - delta
    return _mean(-surrogate + kl_coef * kl, mask, token_average)


def grpo_loss(logp_cur, logp_old, logp_ref, rewards, mask, clip_eps=0.2,
              kl_coef=0.04, norm_mode='group_std', *, correction=None):
    """Group-normalized clipped PPO surrogate, averaged equally by response."""
    return _policy_loss(logp_cur, logp_old, logp_ref, group_advantages(rewards, norm_mode),
                        mask, clip_eps, clip_eps, kl_coef, False, correction)


def dapo_loss(logp_cur, logp_old, logp_ref, rewards, mask, eps_low=0.2,
              eps_high=0.28, kl_coef=0.0, norm_mode='group_std', *, correction=None):
    """Asymmetric clipping with global valid-token averaging."""
    return _policy_loss(logp_cur, logp_old, logp_ref, group_advantages(rewards, norm_mode),
                        mask, eps_low, eps_high, kl_coef, True, correction)


def reinforce_pp_loss(logp_cur, logp_old, logp_ref, rewards, mask,
                       clip_eps=0.2, kl_coef=0.04, *, correction=None):
    """Outcome-only REINFORCE++ with global reward whitening and PPO clipping."""
    r = rewards.detach().float()
    advantage = (r-r.mean()) / r.std(unbiased=False).clamp_min(1e-8)
    return _policy_loss(logp_cur, logp_old, logp_ref, advantage, mask,
                        clip_eps, clip_eps, kl_coef, True, correction)


def rloo_loss(logp_cur, logp_old, logp_ref, rewards, mask,
              clip_eps=0.2, kl_coef=0.04, *, correction=None):
    """Leave-one-out reward baseline with a clipped off-policy surrogate."""
    if rewards.shape[-1] < 2:
        raise ValueError('RLOO requires at least two completions per prompt')
    r = rewards.detach().float()
    baseline = (r.sum(-1, keepdim=True)-r)/(r.shape[-1]-1)
    return _policy_loss(logp_cur, logp_old, logp_ref, r-baseline, mask,
                        clip_eps, clip_eps, kl_coef, False, correction)


def opo_length_weighted_baseline(rewards: Tensor, lengths: Tensor) -> Tensor:
    """Return one baseline per group, retaining a broadcastable last axis."""
    if rewards.shape != lengths.shape:
        raise ValueError('rewards and lengths must match')
    lengths = lengths.detach().float().clamp_min(0)
    return (rewards.detach().float()*lengths).sum(-1, keepdim=True)/lengths.sum(-1, keepdim=True).clamp_min(1)


def maxrl_pass_at_k_loss(logp_cur: Tensor, rewards: Tensor, mask: Tensor) -> Tensor:
    """Finite-group MaxRL: maximize likelihood of sampled verified successes.

    Binary rewards select successes and normalization is per prompt. All-failed
    groups contribute zero; this is not a differentiable empirical pass@k score.
    """
    r = rewards.detach().float()
    seq_logp = (torch.where(mask.bool(), logp_cur.float(), 0)*mask).sum(-1)
    success_weights = r / r.sum(-1, keepdim=True).clamp_min(1)
    return -(success_weights * seq_logp).sum(-1).mean()


def length_penalty_reward(rewards: Tensor, lengths: Tensor, penalty=0.01, target_length=0):
    return rewards - penalty * (lengths-target_length).clamp_min(0).to(rewards.dtype)


def tis_mis_correction(logp_train, logp_infer, advantages, mask, clip_max=2.0, level='sequence'):
    """Return detached corrected advantages using capped IS and outlier masking.

    Ratio is pi_train/pi_infer (sampling policy). Sequence level uses the SUM
    of token log ratios. Ratios below 1/clip_max are masked; upper ratios cap at
    clip_max. Padding never contributes to either ratio or output.
    """
    if clip_max < 1 or level not in ('sequence', 'token'):
        raise ValueError('clip_max must be >=1 and level sequence or token')
    delta = torch.where(mask.bool(), logp_train.detach().float()-logp_infer.detach().float(), 0)
    if level == 'sequence':
        delta = delta.sum(-1, keepdim=True)
    ratio = delta.clamp(-60, 60).exp()
    weight = ratio.clamp(max=clip_max) * (ratio >= 1/clip_max)
    a = advantages.detach()
    if a.ndim == mask.ndim-1:
        a = a.unsqueeze(-1)
    return a * weight * mask


def _ratio_inputs(cur, old, ref, rewards, mask):
    if (cur.shape != old.shape or cur.shape != ref.shape or cur.shape != mask.shape
            or rewards.shape != cur.shape[:-1] or cur.ndim < 2):
        raise ValueError('Expected aligned (..., group, token) logps and (..., group) rewards')
    valid = mask.bool()
    cur = torch.where(valid, cur.float(), 0)
    old = torch.where(valid, old.detach().float(), 0)
    ref = torch.where(valid, ref.detach().float(), 0)
    return cur, old, ref


def _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, token_average):
    if kl_coef < 0:
        raise ValueError('kl_coef must be nonnegative')
    if correction is not None:
        surrogate = surrogate * correction.detach()
    delta = ref - cur
    kl = delta.clamp(-60, 60).expm1() - delta
    return _mean(-surrogate + kl_coef * kl, mask, token_average)


def gspo_loss(logp_cur, logp_old, logp_ref, rewards, mask, clip_eps=0.2,
              kl_coef=0.0, norm_mode='group_std', *, correction=None):
    """GSPO: clip the geometric mean token ratio, weighting responses equally."""
    if not 0 <= clip_eps < 1:
        raise ValueError('clip_eps must be in [0, 1)')
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    lengths = mask.sum(-1, keepdim=True).clamp_min(1)
    ratio = (((cur-old)*mask).sum(-1, keepdim=True)/lengths).clamp(-60, 60).exp()
    advantage = group_advantages(rewards, norm_mode).unsqueeze(-1)
    surrogate = torch.minimum(ratio*advantage, ratio.clamp(1-clip_eps, 1+clip_eps)*advantage)
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, False)



def dr_grpo_loss(logp_cur, logp_old, logp_ref, rewards, mask, clip_eps=0.2,
                 kl_coef=0.0, *, max_completion_length=None, correction=None):
    """Group-mean baseline without whitening, with a fixed token denominator.

    Every response uses the same maximum completion length, including responses
    with padding. By default this is the supplied token-axis capacity.
    """
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    capacity = cur.shape[-1] if max_completion_length is None else max_completion_length
    if capacity < cur.shape[-1] or capacity <= 0:
        raise ValueError('max_completion_length must cover the token-axis capacity')
    loss = _policy_loss(cur, old, ref, group_advantages(rewards, 'none'),
                        mask, clip_eps, clip_eps, kl_coef, True, correction)
    return loss * mask.sum() / (rewards.numel() * capacity)


def gmpo_loss(logp_cur, logp_old, logp_ref, rewards, mask, clip_eps=0.4,
              kl_coef=0.0, norm_mode='group_std', *, correction=None):
    """GMPO: pessimistic token clipping followed by geometric aggregation.

    clip_eps bounds log importance ratios, so the ratio interval is
    [exp(-clip_eps), exp(clip_eps)]. See arXiv:2507.20673, Eq. 4.
    """
    if clip_eps < 0:
        raise ValueError('clip_eps must be nonnegative')
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    lengths = mask.sum(-1, keepdim=True).clamp_min(1)
    log_ratio = (cur-old).clamp(-60, 60)
    clipped_log = log_ratio.clamp(-clip_eps, clip_eps)
    advantage = group_advantages(rewards, norm_mode).unsqueeze(-1)
    # Multiplication by a negative advantage reverses the pessimistic choice.
    pessimistic_log = torch.where(advantage >= 0,
                                 torch.minimum(log_ratio, clipped_log),
                                 torch.maximum(log_ratio, clipped_log))
    ratio = ((pessimistic_log*mask).sum(-1, keepdim=True)/lengths).exp()
    return _finish_surrogate(ratio*advantage, cur, ref, mask, kl_coef, correction, False)


def cispo_loss(logp_cur, logp_old, logp_ref, rewards, mask, eps_low=0.2,
               eps_high=0.28, kl_coef=0.0, norm_mode='group_std', *, correction=None):
    """Clip detached IS weights, leaving the log-policy gradient active."""
    if not 0 <= eps_low <= 1 or eps_high < 0:
        raise ValueError('Invalid IS clipping bounds')
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    weight = (cur.detach()-old).clamp(-60, 60).exp().clamp(1-eps_low, 1+eps_high)
    surrogate = weight * group_advantages(rewards, norm_mode).unsqueeze(-1) * cur
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, True)


def sapo_loss(logp_cur, logp_old, logp_ref, rewards, mask, tau_pos=1.0,
              tau_neg=1.05, kl_coef=0.0, norm_mode='group_std', *, correction=None):
    """SAPO sigmoid surrogate, arXiv:2511.20347 Eq. 6; temperatures are slopes."""
    if tau_pos <= 0 or tau_neg <= 0:
        raise ValueError('SAPO temperatures must be positive')
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    advantage = group_advantages(rewards, norm_mode).unsqueeze(-1)
    tau = torch.where(advantage > 0, tau_pos, tau_neg)
    ratio = (cur-old).clamp(-60, 60).exp()
    surrogate = (4/tau) * torch.sigmoid(tau*(ratio-1)) * advantage
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, False)


def reinforce_zero_loss(logp_cur, logp_old, logp_ref, rewards, mask,
                        kl_coef=0.0, norm_mode='group_std', *, correction=None):
    """Unclipped token IS objective; old logps MUST be the actual sampling policy.

    Train/inference numerical alignment is the caller's responsibility. No
    PPO clipping is applied; log ratios are bounded to [-60, 60] for finite
    FP32 exponentiation.
    """
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    surrogate = (cur-old).clamp(-60, 60).exp() * group_advantages(rewards, norm_mode).unsqueeze(-1)
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, True)


def vimco_loss(log_weights: Tensor, logp_samples: Tensor, mask: Tensor | None = None) -> Tensor:
    """VIMCO surrogate for a log-mean importance-weight bound (Mnih, 2016).

    log_weights has shape (..., K), K>=2. logp_samples is (..., K), or token
    logps (..., K, T) with a matching mask. Keep log_weights differentiable
    for the direct bound gradient, e.g. log_joint - logp_samples. Sampling must
    be on-policy. The returned value is the negative bound with its estimator
    gradient, including the leave-one-out geometric baseline score term.
    """
    if mask is not None:
        if mask.shape != logp_samples.shape or logp_samples.shape[:-1] != log_weights.shape:
            raise ValueError('Token logps/mask must align with sample log weights')
        logp_samples = (torch.where(mask.bool(), logp_samples.float(), 0)*mask).sum(-1)
    if log_weights.shape != logp_samples.shape or log_weights.ndim < 1 or log_weights.shape[-1] < 2:
        raise ValueError('VIMCO needs matching (..., K) tensors with K >= 2')
    logw = log_weights.float()
    k = logw.shape[-1]
    log_k = logw.new_tensor(k).log()
    bound = torch.logsumexp(logw, -1) - log_k
    # Replace only sample i by the geometric mean of the other K-1 weights.
    loo = (logw.sum(-1, keepdim=True)-logw)/(k-1)
    eye = torch.eye(k, device=logw.device, dtype=torch.bool)
    replaced = torch.where(eye, loo.unsqueeze(-1), logw.unsqueeze(-2))
    baseline = torch.logsumexp(replaced, -1)-log_k
    score = ((bound.unsqueeze(-1)-baseline).detach()*logp_samples).sum(-1)
    return -(bound + score-score.detach()).mean()
