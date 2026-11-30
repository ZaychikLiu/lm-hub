"""Full-depth attention residuals with Canon A/B/C/D causal convolutions."""
from lmhub.methods.attnres_canon_abcd import block, ffn, frozen, init, mixer

config_overrides = {"residual": "attnres", "canon_abcd": True, "ffn": "relu2"}
