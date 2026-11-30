"""FP32 positional phases and portable positional attention biases."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    """Rotary phases, with YaRN ramp or a finite Fourier (FoPE) basis.

    YaRN uses a 2048-token reference context and the conventional 1/32
    rotation transition. FoPE clips sub-context frequencies to DC and mixes
    the fundamental and second harmonic with learned, normalized weights.
    Frequencies are reconstructed in FP32, even after module.bfloat16().
    """
    def __init__(self, dim: int, base: float = 10000.0, yarn_scale: float = 1.0,
                 partial_ratio: float = 1.0, fope: bool = False,
                 half_truncated: bool = False):
        super().__init__()
        if dim < 1 or base <= 1 or yarn_scale < 1 or not 0 < partial_ratio <= 1:
            raise ValueError("Invalid rotary dimensions or frequency configuration")
        self.dim = int(dim * partial_ratio) // 2 * 2
        self.rotary_dim = self.dim
        self.half_truncated = half_truncated
        if half_truncated and self.dim < 2:
            raise ValueError("Half-truncated RoPE requires at least one rotary pair")
        self.base, self.yarn_scale, self.fope = base, yarn_scale, fope
        self.reference_length = 2048
        if fope:
            self.harmonic_logits = nn.Parameter(torch.tensor([2.0, -2.0]))
        else:
            self.register_parameter("harmonic_logits", None)

    def forward(self, seq_len: int, device=None, dtype=None, offset: int = 0) -> tuple[Tensor, Tensor]:
        dtype = dtype or torch.float32
        # Explicit FP32 inputs keep the phase computation out of low precision.
        if self.half_truncated:
            n_pairs = self.dim // 2
            rot_pairs = max(1, self.dim // 4)
            active_theta = (1.0 / self.base) ** torch.linspace(
                0.0, 1.0, steps=rot_pairs, device=device, dtype=torch.float32)
            theta = torch.cat((active_theta, torch.zeros(
                n_pairs - rot_pairs, device=device, dtype=torch.float32)))
        else:
            idx = torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
            theta = torch.exp(-math.log(self.base) * idx / max(self.dim, 1))
        if self.yarn_scale > 1:
            rotations = self.reference_length * theta / (2 * math.pi)
            ramp = ((rotations - 1.0) / 31.0).clamp(0.0, 1.0)
            theta = theta * (ramp + (1.0 - ramp) / self.yarn_scale)
        if self.fope:
            theta = torch.where(theta < 2 * math.pi / self.reference_length, 0.0, theta)
        positions = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
        phase = positions[:, None] * theta[None, :]
        cos, sin = phase.cos(), phase.sin()
        if self.fope:
            weights = self.harmonic_logits.float().softmax(0)
            cos = weights[0] * cos + weights[1] * (2.0 * phase).cos()
            sin = weights[0] * sin + weights[1] * (2.0 * phase).sin()
        # Interleaved complex pairs: (x0,x1), (x2,x3), ...
        return cos.repeat_interleave(2, -1).to(dtype), sin.repeat_interleave(2, -1).to(dtype)


class RoPE2D(nn.Module):
    """Independent row/column rotations on disjoint complex pairs.

    ``coordinates`` is [T,2]; otherwise positions use a fixed row-major grid.
    Keeping grid_width fixed (rather than deriving it from T) preserves prefix
    equivalence when a sequence is extended or decoded with an offset.
    """
    def __init__(self, dim: int, base: float = 10000.0, grid_width: int = 1):
        super().__init__()
        if dim < 4 or base <= 1 or grid_width < 1:
            raise ValueError("RoPE2D needs dim >= 4, base > 1, and positive grid_width")
        self.dim = self.rotary_dim = dim // 2 * 2
        self.row_dim = (self.dim // 4) * 2
        self.col_dim = self.dim - self.row_dim
        self.base, self.grid_width = base, grid_width

    def forward(self, seq_len: int, device=None, dtype=None, offset: int = 0,
                coordinates: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if coordinates is None:
            pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.int64)
            coordinates = torch.stack((pos // self.grid_width, pos % self.grid_width), -1)
        elif coordinates.shape != (seq_len, 2):
            raise ValueError("coordinates must have shape (seq_len, 2)")
        coordinates = coordinates.to(device=device, dtype=torch.float32)
        phases = []
        for axis, width in enumerate((self.row_dim, self.col_dim)):
            idx = torch.arange(0, width, 2, device=coordinates.device, dtype=torch.float32)
            freq = torch.exp(-math.log(self.base) * idx / width)
            phases.append(coordinates[:, axis, None] * freq)
        phase = torch.cat(phases, -1).repeat_interleave(2, -1)
        return phase.cos().to(dtype or torch.float32), phase.sin().to(dtype or torch.float32)


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor, partial_dim: int | None = None) -> Tensor:
    d = cos.shape[-1] if partial_dim is None else partial_dim
    if d % 2 or d < 0 or d > x.shape[-1] or d > cos.shape[-1]:
        raise ValueError("Rotary dimension must be even and fit input and phases")
    if d == 0:
        return x
    xr = x[..., :d]
    rotated = torch.stack((-xr[..., 1::2], xr[..., ::2]), dim=-1).flatten(-2)
    result = xr * cos[..., :d].to(x.dtype) + rotated * sin[..., :d].to(x.dtype)
    return torch.cat((result, x[..., d:]), dim=-1)


def apply_qkvo_rotary(q: Tensor, k: Tensor, v: Tensor, cos: Tensor,
                      sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Rotate Q, K and V into the same positional frame (B,H,T,D)."""
    return tuple(apply_rotary_emb(z, cos, sin) for z in (q, k, v))


def inverse_rotary(o: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Return output from its positional frame using the inverse rotation."""
    return apply_rotary_emb(o, cos, -sin)


def build_alibi_bias(n_heads: int, seq_len: int, device, dtype) -> Tensor:
    if n_heads < 1:
        raise ValueError("n_heads must be positive")
    def slopes_power_two(n):
        start = 2 ** (-2 ** -(math.log2(n) - 3))
        return [start ** (i + 1) for i in range(n)]
    n = 2 ** int(math.log2(n_heads))
    slopes = slopes_power_two(n)
    if n < n_heads:
        slopes += slopes_power_two(2 * n)[::2][:n_heads - n]
    slopes_t = torch.tensor(slopes, device=device, dtype=torch.float32)
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    distance = (positions[:, None] - positions[None, :]).abs()
    return (-slopes_t[None, :, None, None] * distance[None, None]).to(dtype)


class GRAPERotaryEmbedding(nn.Module):
    """Ordered rank-two Rodrigues rotations in learned, overlapping planes.

    Unlike RoPE these planes need not commute. ``forward`` applies the
    ordered positional map to B,H,T,D inputs; ``decay_bias`` is GRAPE-A's
    causal path-integral bias when data-dependent decay is enabled.
    """
    def __init__(self, dim: int, base: float = 10000.0, *,
                 data_dependent_decay: bool = False):
        super().__init__()
        if dim < 2 or base <= 1:
            raise ValueError("GRAPE requires dim >= 2 and base > 1")
        self.dim, self.base = dim, base
        self.planes = nn.Parameter(torch.randn(max(1, dim // 2), 2, dim))
        self.decay = nn.Linear(dim, 1) if data_dependent_decay else None

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = x.float()
            pos = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=torch.float32)
            for i in range(self.planes.shape[0]):
                a, b = self.planes[i].float().unbind(0)
                a = torch.nn.functional.normalize(a, dim=-1)
                b = torch.nn.functional.normalize(b - (a * b).sum() * a, dim=-1)
                phase = pos[:, None] * math.exp(-math.log(self.base) * 2 * i / self.dim)
                ya, yb = (y * a).sum(-1, keepdim=True), (y * b).sum(-1, keepdim=True)
                y = y + (phase.cos() - 1) * (ya * a + yb * b) + phase.sin() * (ya * b - yb * a)
        return y.to(x.dtype)

    def decay_bias(self, x: Tensor) -> Tensor:
        if self.decay is None:
            return x.new_zeros((*x.shape[:-1], x.shape[-2]), dtype=torch.float32)
        with torch.autocast(device_type=x.device.type, enabled=False):
            g = torch.nn.functional.logsigmoid(torch.nn.functional.linear(
                x.float(), self.decay.weight.float(), self.decay.bias.float())).squeeze(-1)
            prefix = g.cumsum(-1, dtype=torch.float32)
            return prefix.unsqueeze(-1) - prefix.unsqueeze(-2)


class DroPE(RotaryEmbedding):
    """RoPE-compatible phase provider, becoming identity at the configured step."""
    def __init__(self, dim: int, drope_drop_step: int = -1, **kwargs):
        super().__init__(dim, **kwargs)
        self.drope_drop_step = drope_drop_step
        self.step = 0

    def set_step(self, step: int) -> None:
        if not isinstance(step, int) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        self.step = step

    def forward(self, seq_len: int, device=None, dtype=None, offset: int = 0):
        cos, sin = super().forward(seq_len, device, dtype, offset)
        if 0 <= self.drope_drop_step <= self.step:
            return torch.ones_like(cos), torch.zeros_like(sin)
        return cos, sin


class InklingRelPosBias(nn.Module):
    """Content-dependent relative bias, optionally with causal distance keys.

    rel_extent selects clipped [0, rel_extent) indexing. Omitting it retains
    the old signed-distance table layout for existing checkpoints. Scores are
    unscaled by default; scale_by_sqrt_d explicitly enables the legacy scale.
    Future positions must still be masked by the attention caller.
    """
    def __init__(self, d_model: int, n_heads: int, d_rel: int = 16,
                 max_dist: int = 128, *, rel_extent: int | None = None,
                 scale_by_sqrt_d: bool = False):
        super().__init__()
        if min(d_model, n_heads, d_rel, max_dist) < 1 or (rel_extent is not None and rel_extent < 1):
            raise ValueError("Inkling dimensions must be positive")
        self.n_heads, self.d_rel, self.max_dist = n_heads, d_rel, max_dist
        self.rel_extent, self.scale_by_sqrt_d = rel_extent, scale_by_sqrt_d
        self.query = nn.Linear(d_model, n_heads * d_rel, bias=False)
        self.relative = nn.Embedding(2 * max_dist + 1 if rel_extent is None else rel_extent, d_rel)

    def forward(self, x: Tensor, key_len: int | None = None) -> Tensor:
        b, t, _ = x.shape
        s = t if key_len is None else key_len
        q = self.query(x).view(b, t, self.n_heads, self.d_rel).transpose(1, 2)
        row = torch.arange(t, device=x.device) + s - t
        col = torch.arange(s, device=x.device)
        distance = row[:, None] - col[None, :]
        if self.rel_extent is None:
            distance = distance.clamp(-self.max_dist, self.max_dist) + self.max_dist
        else:
            distance = distance.clamp(0, self.rel_extent - 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = torch.einsum('bhtd,tsd->bhts', q.float(), self.relative(distance).float())
            return logits / math.sqrt(self.d_rel) if self.scale_by_sqrt_d else logits


class PoPEEmbedding(nn.Module):
    """Polar Coordinate Positional Embedding (arXiv:2509.10534).

    Decouples positive magnitudes via softplus from rotary phase offsets so the
    inner product depends strictly on relative position (t_q - t_k).
    """

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        if dim < 2 or dim % 2 != 0 or base <= 1:
            raise ValueError("PoPEEmbedding requires even dim >= 2 and base > 1")
        self.dim = dim
        self.base = base
        self.n_pairs = dim // 2
        self.phase_bias = nn.Parameter(torch.zeros(self.n_pairs))

    def forward(self, q: Tensor, k: Tensor, offset: int = 0, q_only: bool = False) -> tuple[Tensor, Tensor]:
        if q.shape[-1] != self.dim or k.shape[-1] != self.dim:
            raise ValueError(f"Expected last dimension {self.dim}, got {q.shape[-1]} and {k.shape[-1]}")
        t_q, t_k = q.shape[-2], k.shape[-2]
        with torch.autocast(device_type=q.device.type, enabled=False):
            idx = torch.arange(self.n_pairs, device=q.device, dtype=torch.float32)
            theta = torch.exp(-math.log(self.base) * idx / self.n_pairs)
            q_pairs = q.float().reshape(*q.shape[:-1], self.n_pairs, 2)
            mu_q = F.softplus(q_pairs.mean(-1))
            pos_k = torch.arange(offset, offset + t_k, device=q.device, dtype=torch.float32)
            if t_q == t_k:
                pos_q = pos_k
            elif t_q < t_k:
                pos_q = pos_k[t_k - t_q:]
            else:
                pos_q = torch.arange(offset, offset + t_q, device=q.device, dtype=torch.float32)
            clamp_bias = self.phase_bias.float().clamp(-math.pi, math.pi)
            phi_q = pos_q[:, None] * theta[None, :] - clamp_bias[None, :]
            q_rot = torch.stack((mu_q * phi_q.cos(), mu_q * phi_q.sin()), dim=-1).flatten(-2)
            if q_only:
                return q_rot.to(q.dtype), k
            k_pairs = k.float().reshape(*k.shape[:-1], self.n_pairs, 2)
            mu_k = F.softplus(k_pairs.mean(-1))
            phi_k = pos_k[:, None] * theta[None, :]
            k_rot = torch.stack((mu_k * phi_k.cos(), mu_k * phi_k.sin()), dim=-1).flatten(-2)
        return q_rot.to(q.dtype), k_rot.to(k.dtype)
