"""Portable normalization layers with FP32 reduction statistics."""
from __future__ import annotations

import torch
from torch import nn, Tensor


def _rms(x: Tensor, eps: float) -> Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return _rms(x, self.eps) * self.weight.to(x.dtype)


class ZeroCenteredRMSNorm(RMSNorm):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(dim, eps)
        nn.init.zeros_(self.weight)
        # Offset parameter is centered around 0 (effective scale 1 + weight), so
        # decoupled weight decay pulls the effective scale toward 1 rather than 0.
        self.weight._lmhub_allow_wd = True

    def forward(self, x: Tensor) -> Tensor:
        return _rms(x, self.eps) * (1.0 + self.weight).to(x.dtype)


class GatedNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(dim, eps)
        self.gate = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x) * self.gate(x).sigmoid()


class DyT(nn.Module):
    def __init__(self, dim: int, alpha_init: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.weight.to(x.dtype) * torch.tanh(self.alpha.to(x.dtype) * x) + self.bias.to(x.dtype)


class ParamFreeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return _rms(x, self.eps)


class SeedNorm(RMSNorm):
    """Stabilized RMS reference: scalar residual gain times channel scale.

    The scalar gain starts at 1/sqrt(2) for a two-branch residual sum;
    channel weights start at one, distinct from zero-centered RMS weights.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(dim, eps)
        self.alpha = nn.Parameter(torch.tensor(2.0 ** -0.5))

    def forward(self, x: Tensor) -> Tensor:
        return self.alpha.to(x.dtype) * super().forward(x)


class AVNorm(nn.Module):
    """Adaptive RMS variance normalization with positive scale and affine bias."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.log_scale = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return (_rms(x.float(), self.eps) * self.log_scale.float().exp()
                + self.bias.float()).to(x.dtype)


class Derf(nn.Module):
    """Learned error-function transform, arXiv:2512.10938."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.shift = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return (self.gamma.float() * torch.erf(self.alpha.float() * x.float()
                + self.shift.float()) + self.beta.float()).to(x.dtype)


class LayerNormWrapper(nn.LayerNorm):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(dim, eps=eps)


def build_norm(norm_type: str, dim: int, eps: float = 1e-6) -> nn.Module:
    norms = {"rmsnorm": RMSNorm, "zero_centered_rmsnorm": ZeroCenteredRMSNorm,
             "param_free_rmsnorm": ParamFreeRMSNorm, "seednorm": SeedNorm,
             "avnorm": AVNorm, "derf": Derf, "gated_norm": GatedNorm, "dyt": DyT, "layernorm": LayerNormWrapper}
    if norm_type not in norms:
        raise ValueError(f"Unknown normalization: {norm_type}")
    return DyT(dim) if norm_type == "dyt" else norms[norm_type](dim, eps)
