"""Portable outcome-reward policy gradients; final two axes are group and token.

Log probabilities have shape (..., G, T), rewards (..., G), and masks match
log probabilities. Inputs from rollout/reference policies are always detached.
These are reference objectives, not distributed trainer implementations.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
import torch.nn.functional as F


def _mean(x: Tensor, mask: Tensor, token_average: bool = True) -> Tensor:
    mask = mask.to(x.dtype)
    x = torch.where(mask.bool(), x, torch.zeros_like(x))
    if token_average:
        return (x * mask).sum() / mask.sum().clamp_min(1)
    valid = mask.sum(-1) > 0
    means = (x * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    return (means * valid).sum() / valid.sum().clamp_min(1)


def group_advantages(rewards: Tensor, norm_mode: str = 'group_std') -> Tensor:
    if rewards.ndim < 1 or rewards.numel() == 0:
        raise ValueError('rewards must be nonempty with at least one dimension')
    if not torch.isfinite(rewards).all():
        raise ValueError('rewards must be finite')
    if norm_mode not in ('group_std', 'batch_std', 'none', 'group_mean'):
        raise ValueError('norm_mode must be group_std, batch_std, or none')
    r = rewards.detach().double()
    group_const = r.amax(-1, keepdim=True) == r.amin(-1, keepdim=True)
    advantage = torch.where(group_const, torch.zeros_like(r), r - r.mean(-1, keepdim=True))
    if norm_mode == 'group_std':
        std = advantage.square().mean(-1, keepdim=True).sqrt()
        advantage = torch.where(
            group_const | (std <= 0),
            torch.zeros_like(advantage),
            advantage / std.clamp_min(1e-8),
        )
    elif norm_mode == 'batch_std':
        batch_const = advantage.amax() == advantage.amin()
        std = advantage.square().mean().sqrt()
        advantage = torch.where(
            batch_const | (std <= 0),
            torch.zeros_like(advantage),
            advantage / std.clamp_min(1e-8),
        )
    return advantage.float()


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
    if rewards.numel() == 0 or not torch.isfinite(rewards).all():
        raise ValueError('rewards must be nonempty and finite')
    r = rewards.detach().double()
    const = r.amax() == r.amin()
    centered = torch.where(const, torch.zeros_like(r), r - r.mean())
    std = centered.square().mean().sqrt()
    advantage = torch.where(const | (std <= 0), torch.zeros_like(centered), centered / std.clamp_min(1e-8)).float()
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

    Nonnegative rewards select successes and normalization is per prompt.
    All-failed groups contribute zero; this is not a differentiable empirical
    pass@k score.
    """
    if logp_cur.ndim < 2 or min(logp_cur.shape) == 0:
        raise ValueError('Expected nonempty (..., group, token) logp_cur')
    if logp_cur.shape != mask.shape or rewards.shape != logp_cur.shape[:-1]:
        raise ValueError('Expected aligned (..., group, token) logps/mask and (..., group) rewards')
    if not torch.isfinite(rewards).all():
        raise ValueError('rewards must be finite')
    valid = mask.bool()
    weights_tok = torch.where(valid, mask.detach().float(), 0.0)
    seq_logp = (torch.where(valid, logp_cur.float(), 0.0) * weights_tok).sum(-1)
    seq_valid = valid.any(-1)
    r = torch.where(seq_valid, rewards.detach().float().clamp_min(0.0), 0.0)
    r_sum = r.sum(-1, keepdim=True)
    safe_sum = torch.where(r_sum > 0, r_sum, torch.ones_like(r_sum))
    success_weights = torch.where(r_sum > 0, r / safe_sum, torch.zeros_like(r))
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


def _reduce_pair_logp(logp: Tensor, mask: Tensor | None, *, average: bool) -> tuple[Tensor, Tensor | None]:
    if mask is not None:
        if mask.shape != logp.shape:
            raise ValueError('logp and mask must have identical shapes')
        valid = mask.bool()
        masked = torch.where(valid, logp.float(), 0.0)
        counts = valid.to(torch.float32).sum(-1)
        total = masked.sum(-1)
        return (total / counts.clamp_min(1) if average else total), counts > 0
    if logp.ndim >= 2:
        return (logp.float().mean(-1) if average else logp.float().sum(-1)), None
    return logp.float(), None


def _pair_mean(loss: Tensor, chosen_valid: Tensor | None, rejected_valid: Tensor | None) -> Tensor:
    valid = chosen_valid
    if rejected_valid is not None:
        valid = rejected_valid if valid is None else (valid & rejected_valid)
    if valid is None:
        return loss.mean()
    weights = valid.to(loss.dtype)
    return (torch.where(valid, loss, 0.0) * weights).sum() / weights.sum().clamp_min(1)


def dpo_loss(
    chosen_logp: Tensor,
    rejected_logp: Tensor,
    ref_chosen_logp: Tensor,
    ref_rejected_logp: Tensor,
    chosen_mask: Tensor | None = None,
    rejected_mask: Tensor | None = None,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Direct Preference Optimization loss (Rafailov et al., 2023)."""
    if beta <= 0 or not math.isfinite(beta):
        raise ValueError('beta must be positive and finite')
    if not 0.0 <= label_smoothing <= 0.5:
        raise ValueError('label_smoothing must be in [0, 0.5]')
    if chosen_logp.shape != ref_chosen_logp.shape or rejected_logp.shape != ref_rejected_logp.shape:
        raise ValueError('Policy and reference log probabilities must match in shape')
    pi_w, valid_w = _reduce_pair_logp(chosen_logp, chosen_mask, average=False)
    pi_l, valid_l = _reduce_pair_logp(rejected_logp, rejected_mask, average=False)
    ref_w, _ = _reduce_pair_logp(ref_chosen_logp.detach(), chosen_mask, average=False)
    ref_l, _ = _reduce_pair_logp(ref_rejected_logp.detach(), rejected_mask, average=False)
    if pi_w.shape != pi_l.shape:
        raise ValueError('Reduced chosen and rejected sequence shapes must match')
    logits = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    loss = -F.logsigmoid(logits)
    if label_smoothing > 0.0:
        loss = (1.0 - label_smoothing) * loss - label_smoothing * F.logsigmoid(-logits)
    return _pair_mean(loss, valid_w, valid_l)


def simpo_loss(
    chosen_logp: Tensor,
    rejected_logp: Tensor,
    chosen_mask: Tensor | None = None,
    rejected_mask: Tensor | None = None,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> Tensor:
    """Reference-free length-normalized preference loss (Meng et al., 2024)."""
    if beta <= 0 or not math.isfinite(beta) or gamma < 0 or not math.isfinite(gamma):
        raise ValueError('beta must be positive and gamma nonnegative')
    avg_w, valid_w = _reduce_pair_logp(chosen_logp, chosen_mask, average=True)
    avg_l, valid_l = _reduce_pair_logp(rejected_logp, rejected_mask, average=True)
    if avg_w.shape != avg_l.shape:
        raise ValueError('Reduced chosen and rejected sequence shapes must match')
    loss = -F.logsigmoid(beta * (avg_w - avg_l) - gamma)
    return _pair_mean(loss, valid_w, valid_l)


def orpo_loss(
    chosen_logp: Tensor,
    rejected_logp: Tensor,
    chosen_mask: Tensor | None = None,
    rejected_mask: Tensor | None = None,
    lam: float = 0.1,
) -> Tensor:
    """Monolithic SFT plus log-odds-ratio preference loss (Hong et al., 2024)."""
    if lam < 0 or not math.isfinite(lam):
        raise ValueError('lam must be nonnegative and finite')
    avg_w, valid_w = _reduce_pair_logp(chosen_logp, chosen_mask, average=True)
    avg_l, valid_l = _reduce_pair_logp(rejected_logp, rejected_mask, average=True)
    if avg_w.shape != avg_l.shape:
        raise ValueError('Reduced chosen and rejected sequence shapes must match')

    def _log_odds(avg_logp: Tensor) -> Tensor:
        safe = avg_logp.clamp(max=-1e-7)
        log_1m_p = (-torch.expm1(safe)).clamp_min(1e-7).log()
        return avg_logp - log_1m_p

    log_odds_ratio = _log_odds(avg_w) - _log_odds(avg_l)
    loss = -avg_w + lam * (-F.logsigmoid(log_odds_ratio))
    return _pair_mean(loss, valid_w, valid_l)


def high_entropy_token_mask(
    token_entropy: Tensor,
    mask: Tensor | None = None,
    top_frac: float = 0.2,
) -> Tensor:
    """Select the top ``top_frac`` highest-entropy valid tokens (Wang et al., 2025)."""
    if not 0.0 <= top_frac <= 1.0 or not math.isfinite(top_frac):
        raise ValueError('top_frac must be in [0, 1]')
    if mask is not None and mask.shape != token_entropy.shape:
        raise ValueError('mask must match token_entropy shape')
    valid = torch.ones_like(token_entropy, dtype=torch.bool) if mask is None else mask.bool()
    out = torch.zeros_like(token_entropy, dtype=torch.float32)
    flat_valid = valid.reshape(-1)
    n_valid = int(flat_valid.sum().item())
    if n_valid == 0 or top_frac == 0.0:
        return out
    if top_frac == 1.0:
        return valid.to(torch.float32)
    flat_ent = token_entropy.detach().float().reshape(-1)
    valid_idx = flat_valid.nonzero(as_tuple=False).squeeze(-1)
    k = min(n_valid, max(1, math.ceil(top_frac * n_valid)))
    chosen = valid_idx[flat_ent[valid_idx].topk(k).indices]
    out.reshape(-1)[chosen] = 1.0
    return out


def clip_cov_mask(
    logp_cur: Tensor,
    advantages: Tensor,
    mask: Tensor | None = None,
    top_frac: float = 0.002,
) -> Tensor:
    """Mask out the top ``top_frac`` positive-covariance tokens to prevent entropy collapse."""
    if not 0.0 <= top_frac <= 1.0 or not math.isfinite(top_frac):
        raise ValueError('top_frac must be in [0, 1]')
    if mask is not None and mask.shape != logp_cur.shape:
        raise ValueError('mask must match logp_cur shape')
    adv = advantages.detach().float()
    if adv.ndim == logp_cur.ndim - 1 and adv.shape == logp_cur.shape[:-1]:
        adv = adv.unsqueeze(-1).expand_as(logp_cur)
    elif adv.shape != logp_cur.shape:
        raise ValueError('advantages must match logp_cur or its leading dimensions')
    valid = torch.ones_like(logp_cur, dtype=torch.bool) if mask is None else mask.bool()
    keep = valid.to(torch.float32)
    n_valid = int(valid.sum().item())
    if n_valid == 0 or top_frac == 0.0:
        return keep
    logp_f = logp_cur.detach().float()
    valid_f = valid.to(torch.float32)
    mean_logp = (torch.where(valid, logp_f, 0.0) * valid_f).sum() / n_valid
    mean_adv = (torch.where(valid, adv, 0.0) * valid_f).sum() / n_valid
    cov = (logp_f - mean_logp) * (adv - mean_adv)
    pos_mask = valid & (cov > 0)
    n_pos = int(pos_mask.sum().item())
    if n_pos == 0:
        return keep
    k = min(n_pos, max(1, math.ceil(top_frac * n_valid)))
    pos_idx = pos_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    top_pos = pos_idx[cov.reshape(-1)[pos_idx].topk(k).indices]
    keep.reshape(-1)[top_pos] = 0.0
    return keep


def asymmetric_advantage_weight(
    advantages: Tensor,
    pos_weight: float = 0.1,
    neg_weight: float = 1.0,
) -> Tensor:
    """Return detached W-REINFORCE asymmetric weights for positive vs non-positive advantages."""
    if pos_weight < 0 or neg_weight < 0 or not (math.isfinite(pos_weight) and math.isfinite(neg_weight)):
        raise ValueError('pos_weight and neg_weight must be finite and nonnegative')
    adv = advantages.detach()
    dtype = adv.dtype if adv.is_floating_point() else torch.float32
    pos = torch.full_like(adv, pos_weight, dtype=dtype)
    neg = torch.full_like(adv, neg_weight, dtype=dtype)
    return torch.where(adv > 0, pos, neg)


def implicit_prm_loss(
    logp_cur: Tensor,
    logp_ref: Tensor,
    outcome_labels: Tensor,
    mask: Tensor | None = None,
    beta: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """PRIME implicit process reward loss and detached token-level rewards."""
    if beta <= 0 or not math.isfinite(beta):
        raise ValueError('beta must be positive and finite')
    if logp_cur.shape != logp_ref.shape or logp_cur.ndim < 1:
        raise ValueError('logp_cur and logp_ref must have identical nonempty shapes')
    if outcome_labels.shape != logp_cur.shape[:-1]:
        raise ValueError('outcome_labels must match leading dimensions of logp_cur')
    if mask is not None and mask.shape != logp_cur.shape:
        raise ValueError('mask must match logp_cur shape')
    labels = outcome_labels.detach().float()
    if not torch.isfinite(labels).all() or (labels < 0).any() or (labels > 1).any():
        raise ValueError('outcome_labels must be finite and in [0, 1]')
    valid = torch.ones_like(logp_cur, dtype=torch.bool) if mask is None else mask.bool()
    token_rewards = beta * torch.where(valid, logp_cur.float() - logp_ref.detach().float(), 0.0)
    seq_rewards = token_rewards.sum(-1)
    bce = F.binary_cross_entropy_with_logits(seq_rewards, labels, reduction='none')
    if mask is not None:
        seq_valid = valid.any(-1)
        weights = seq_valid.to(bce.dtype)
        prm_loss = (torch.where(seq_valid, bce, 0.0) * weights).sum() / weights.sum().clamp_min(1)
    else:
        prm_loss = bce.mean()
    return prm_loss, token_rewards.detach()


def decoupled_gae(
    rewards: Tensor,
    values: Tensor,
    mask: Tensor | None = None,
    gamma: float = 1.0,
    lam_actor: float = 0.95,
    lam_critic: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """VC-PPO decoupled GAE using distinct lambda parameters for actor and critic."""
    if rewards.shape != values.shape or rewards.ndim < 1:
        raise ValueError('rewards and values must have identical nonempty shapes')
    if mask is not None and mask.shape != rewards.shape:
        raise ValueError('mask must match rewards shape')
    if not (0.0 <= gamma <= 1.0 and 0.0 <= lam_actor <= 1.0 and 0.0 <= lam_critic <= 1.0):
        raise ValueError('gamma, lam_actor, and lam_critic must lie in [0, 1]')
    r = rewards.detach().float()
    v = values.detach().float()
    valid = torch.ones_like(r, dtype=torch.bool) if mask is None else mask.bool()
    valid_f = valid.to(torch.float32)
    r = torch.where(valid, r, 0.0)
    v = torch.where(valid, v, 0.0)
    t_steps = r.shape[-1]
    actor_adv = torch.zeros_like(r)
    critic_adv = torch.zeros_like(r)
    next_actor = torch.zeros_like(r[..., 0])
    next_critic = torch.zeros_like(r[..., 0])
    next_v = torch.zeros_like(r[..., 0])
    next_valid = torch.zeros_like(valid_f[..., 0])
    for t in range(t_steps - 1, -1, -1):
        vt = valid_f[..., t]
        delta = (r[..., t] + gamma * next_v * next_valid - v[..., t]) * vt
        next_actor = (delta + gamma * lam_actor * next_valid * next_actor) * vt
        next_critic = (delta + gamma * lam_critic * next_valid * next_critic) * vt
        actor_adv[..., t] = next_actor
        critic_adv[..., t] = next_critic
        next_v = v[..., t]
        next_valid = vt
    value_targets = (v + critic_adv) * valid_f
    return actor_adv, value_targets


def ppo_value_loss(
    values: Tensor,
    old_values: Tensor,
    returns: Tensor,
    mask: Tensor | None = None,
    clip_eps: float = 0.2,
) -> Tensor:
    """Clipped PPO value function loss."""
    if values.shape != old_values.shape or values.shape != returns.shape:
        raise ValueError('values, old_values, and returns must have identical shapes')
    if mask is not None and mask.shape != values.shape:
        raise ValueError('mask must match values shape')
    if clip_eps < 0 or not math.isfinite(clip_eps):
        raise ValueError('clip_eps must be finite and nonnegative')
    v = values.float()
    old_v = old_values.detach().float()
    ret = returns.detach().float()
    v_clipped = old_v + (v - old_v).clamp(-clip_eps, clip_eps)
    vf_loss = 0.5 * torch.maximum((v - ret).square(), (v_clipped - ret).square())
    active = torch.ones_like(v) if mask is None else mask
    return _mean(vf_loss, active, token_average=True)


def soft_overlong_reward(
    rewards: Tensor,
    lengths: Tensor,
    max_len: int,
    cache_len: int,
    penalty: float = 1.0,
) -> Tensor:
    """DAPO soft overlong punishment ramping linearly over [max_len - cache_len, max_len]."""
    if rewards.shape != lengths.shape:
        raise ValueError('rewards and lengths must match')
    if max_len < 1 or cache_len < 0 or cache_len > max_len:
        raise ValueError('Require max_len >= 1 and 0 <= cache_len <= max_len')
    if penalty < 0 or not math.isfinite(penalty):
        raise ValueError('penalty must be finite and nonnegative')
    lens = lengths.detach().float().clamp_min(0)
    if cache_len == 0:
        frac = (lens > max_len).to(torch.float32)
    else:
        soft_start = max_len - cache_len
        frac = ((lens - soft_start) / cache_len).clamp(0.0, 1.0)
    return rewards - (penalty * frac).to(rewards.dtype)


def agentic_staleness_mask(
    action_mask: Tensor,
    token_policy_version: Tensor,
    current_version: int,
    max_staleness: int = 2,
    truncated: Tensor | None = None,
) -> Tensor:
    """Filter action tokens by policy-version staleness and optional truncation flags."""
    if action_mask.shape != token_policy_version.shape:
        raise ValueError('action_mask and token_policy_version must match in shape')
    if current_version < 0 or max_staleness < 0:
        raise ValueError('current_version and max_staleness must be nonnegative')
    age = current_version - token_policy_version.detach()
    keep = action_mask.bool() & (age >= 0) & (age <= max_staleness)
    if truncated is not None:
        if truncated.ndim == action_mask.ndim - 1 and truncated.shape == action_mask.shape[:-1]:
            not_trunc = ~truncated.bool().unsqueeze(-1)
        elif truncated.shape == action_mask.shape:
            not_trunc = ~truncated.bool()
        else:
            raise ValueError('truncated must match action_mask or its leading sequence shape')
        keep = keep & not_trunc
    return keep.to(torch.float32)


def opo_loss(
    logp_cur: Tensor,
    logp_old: Tensor,
    logp_ref: Tensor,
    rewards: Tensor,
    mask: Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    *,
    correction: Tensor | None = None,
) -> Tensor:
    """OPO: token-averaged clipped surrogate with length-weighted group baseline."""
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    if clip_eps < 0 or kl_coef < 0:
        raise ValueError('clip_eps and kl_coef must be nonnegative')
    lengths = torch.where(mask.bool(), mask.detach().float(), 0.0).sum(-1)
    baseline = opo_length_weighted_baseline(rewards, lengths)
    advantage = rewards.detach().float() - baseline
    return _policy_loss(cur, old, ref, advantage, mask, clip_eps, clip_eps, kl_coef, True, correction)
