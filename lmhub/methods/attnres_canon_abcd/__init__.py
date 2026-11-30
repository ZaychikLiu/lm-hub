"""Block AttnRes with identity-initialized causal Canon taps A, B, C and D.

The hooks use LM Hub's GQA shell and depth aggregation. They preserve its
normalization and initialization conventions rather than importing another
project's training shell or fused kernels.
"""
import torch
from torch import nn
from torch.nn import functional as F

from lmhub.models.mixers.attention import StandardAttentionMixer, _heads, _apply_position
from lmhub.models.macro.moe import DenseFFN


class Canon(nn.Module):
    """Residual depthwise causal convolution on B,T,D; identity at initialization."""
    def __init__(self, width, size=4):
        super().__init__()
        self.size = size
        self.weight = nn.Parameter(torch.zeros(width, 1, size))

    def forward(self, x):
        y = F.conv1d(F.pad(x.transpose(1, 2), (self.size - 1, 0)),
                     self.weight.to(x.dtype), groups=x.shape[-1])
        return x + y.transpose(1, 2)


def group_starts(layers, groups):
    whole, extra = divmod(layers, groups)
    sizes = (whole + 1,) * extra + (whole,) * (groups - extra)
    starts = [0]
    for size in sizes[:-1]:
        starts.append(starts[-1] + size)
    return tuple(starts)


class CanonAttention(StandardAttentionMixer):
    def __init__(self, config, layer):
        super().__init__(config, layer, "gqa", config.pe)
        self.canon_qkv = nn.ModuleList([
            Canon(self.n_heads * self.head_dim),
            Canon(self.n_kv_heads * self.head_dim),
            Canon(self.n_kv_heads * self.head_dim),
        ])

    def _project(self, x, shared_kv=None):
        if shared_kv is not None:
            raise ValueError("Canon attention requires full-sequence local KV")
        q, k, v = [tap(proj(x)) for tap, proj in
                   zip(self.canon_qkv, (self.q_proj, self.k_proj, self.v_proj))]
        q = self.q_norm(_heads(q, self.n_heads))
        k = self.k_norm(_heads(k, self.n_kv_heads))
        v = self.v_norm(_heads(v, self.n_kv_heads))
        q, k = _apply_position(self.rotary, q, k)
        return q, k, v


class CanonMLP(DenseFFN):
    def __init__(self, config):
        super().__init__(config)
        self.canon = Canon(config.d_ff)

    def forward(self, x, token_ids=None):
        up = self.canon(self.w_up(x))
        if self.w_gate is None:
            h = F.relu(up).square()
        else:
            h = F.silu(self.w_gate(x)) * up
            if self.clamp > 0:
                h = h.clamp(-self.clamp, self.clamp)
        return self.w_down(h), x.new_zeros((), dtype=torch.float32)


def config_overrides(config):
    return {"residual": "block_attnres", "canon_abcd": True,
            "attnres_blocks": config.option("groups"), "ffn": "relu2"}


def mixer(config, layer):
    return CanonAttention(config, layer)


def ffn(config, layer):
    return CanonMLP(config)


def block(block, config, layer):
    # The plugin places B on Q/K/V and D before the FFN activation. Disable
    # generic shell taps so these four sites are each applied exactly once.
    if hasattr(block, "canon"):
        block.canon = None
    # A/C act on the depth-read inputs, before the shell's pre-normalization.
    block.norm1 = nn.Sequential(Canon(config.d_model), block.norm1)
    block.norm2 = nn.Sequential(Canon(config.d_model), block.norm2)
    return block


frozen = ()


@torch.no_grad()
def init(model):
    for module in model.modules():
        if isinstance(module, Canon):
            nn.init.zeros_(module.weight)
    from lmhub.methods import freeze_unused_shell
    freeze_unused_shell(model)


def check(config):
    groups = config.option("groups")
    if type(groups) is not int or not 1 <= groups <= config.n_layers:
        raise ValueError("groups must be between one and the layer count")
