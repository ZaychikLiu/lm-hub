"""Parameter-efficient adaptation, distillation, and model merging."""
from .peft_distill_merge import (
    LoRALinear, DoRALinear, inject_lora, opd_loss, topk_sparse_kd_loss,
    dft_loss, context_distillation_loss, merge_models, upcycle_layers,
)

__all__ = [
    "LoRALinear", "DoRALinear", "inject_lora", "opd_loss", "topk_sparse_kd_loss",
    "dft_loss", "context_distillation_loss", "merge_models", "upcycle_layers",
]

from .peft_distill_merge import NoRALinear, inject_nora, scheduled_kl_distill_loss, entmax_loss

__all__ += ["NoRALinear", "inject_nora", "scheduled_kl_distill_loss", "entmax_loss"]
