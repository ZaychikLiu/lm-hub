"""One sigmoid output gate per query head, explicitly optimized with AdamW."""
from lmhub.methods.gated_attention import check, config_overrides, init, mixer
