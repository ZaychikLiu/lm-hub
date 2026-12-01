"""Multi-head latent attention with decoupled RoPE and QK RMSNorm."""
from lmhub.methods import freeze_unused_shell as init

config_overrides = {
    "mixer": "mla",
    "pe": "rope",
    "qk_norm": True,
    "mla_qk_norm": True,
    "mla_absorb_decode": False,
    "rope_head_dim": 16,
}
