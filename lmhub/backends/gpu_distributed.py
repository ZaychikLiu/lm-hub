"""FSDP2 plans and opt-in runtime wiring. Importing this module needs no GPU stack."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import os

from .dispatch import resolve_backend


@dataclass(frozen=True)
class FSDP2Plan:
    world_size: int = 1
    local_rank: int = 0
    precision: str = "fp32"
    reshard_after_forward: bool = True
    cpu_offload: bool = False
    backend: str = "cuda_torch"
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    seq_len: int = 128

    @property
    def global_batch_tokens(self) -> int:
        return self.world_size * self.micro_batch_size * self.gradient_accumulation_steps * self.seq_len


def validate_fsdp2_plan(plan: FSDP2Plan, config=None, protocol=None) -> dict:
    for field in ("world_size", "micro_batch_size", "gradient_accumulation_steps", "seq_len"):
        value = getattr(plan, field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    if not 0 <= plan.local_rank < plan.world_size:
        raise ValueError("local_rank must lie within world_size")
    if plan.precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("precision must be fp32, bf16 or fp16")
    if plan.backend not in ("cuda_torch", "cuda_flash_attn", "cuda_linear_triton"):
        raise ValueError("FSDP2 requires a CUDA backend")
    if config is not None:
        config.validate()
        if config.seq_len != plan.seq_len:
            raise ValueError("plan/config sequence lengths differ")
    if protocol is not None:
        if protocol.seq_len != plan.seq_len or protocol.global_batch_tokens != plan.global_batch_tokens:
            raise ValueError("plan must preserve protocol sequence and global token batch")
        if protocol.precision != plan.precision:
            raise ValueError("plan precision differs from frozen protocol")
        if config is not None and protocol.vocab_size != config.vocab_size:
            raise ValueError("config vocabulary differs from frozen protocol")
    return {"valid": True, "dry_run": True, "plan": asdict(plan),
            "global_batch_tokens": plan.global_batch_tokens,
            "optimizer_after_sharding": True, "compile_after_sharding": True,
            "checkpoint_format": "torch.distributed.checkpoint"}


def build_fsdp2_plan(config=None, protocol=None, **kwargs) -> FSDP2Plan:
    if config is not None:
        kwargs.setdefault("seq_len", config.seq_len)
    plan = FSDP2Plan(**kwargs)
    validate_fsdp2_plan(plan, config, protocol)
    return plan


def load_optional_runtime(name: str):
    """Return the real runtime module for explicit caller kernel integration."""
    packages = {"triton": "triton", "flash_attn": "flash_attn", "megatron_core": "megatron.core"}
    if name not in packages:
        raise ValueError(f"Unknown runtime {name!r}")
    try:
        return importlib.import_module(packages[name])
    except (ImportError, OSError) as exc:
        raise ImportError(f"Optional runtime {name!r} requires a compatible {packages[name]} installation") from exc


def apply_fsdp2(model, plan: FSDP2Plan, *, dry_run: bool = False, block_names=None):
    """Shard blocks bottom-up and then root; create optimizer and compile only after this call.

    Model-owned FP32 recurrent/rotary/router math remains the model's obligation.
    Already-materialized model parameters are required (meta initialization is not
    silently performed). This function does not substitute attention kernels.
    """
    if hasattr(model, "_orig_mod"):
        raise ValueError("apply_fsdp2 must be called before torch.compile")
    report = validate_fsdp2_plan(plan)
    names = list(block_names) if block_names is not None else [
        name for name, _ in model.named_modules() if name.startswith("blocks.") and name.count(".") == 1
    ]
    modules = dict(model.named_modules())
    if len(set(names)) != len(names) or any(not name or name not in modules for name in names):
        raise ValueError("block_names must be distinct, existing non-root modules")
    if dry_run:
        return {**report, "shard_order": sorted(names, key=lambda x: x.count("."), reverse=True) + ["<root>"]}
    resolve_backend(plan.backend, formal=True)
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    try:
        from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy, CPUOffloadPolicy
    except ImportError as exc:
        raise ImportError("FSDP2 requires PyTorch exposing torch.distributed.fsdp.fully_shard") from exc
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Materialize and initialize model parameters before apply_fsdp2")
    local_rank = int(os.environ.get("LOCAL_RANK", plan.local_rank))
    if local_rank != plan.local_rank or local_rank >= torch.cuda.device_count():
        raise ValueError("plan local_rank must match LOCAL_RANK and an available CUDA device")
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        if int(os.environ.get("WORLD_SIZE", "0")) != plan.world_size:
            raise ValueError("Launch with torchrun WORLD_SIZE matching the plan")
        dist.init_process_group("nccl")
    if dist.get_world_size() != plan.world_size:
        raise ValueError("initialized process group world size differs from plan")
    mesh = init_device_mesh("cuda", (plan.world_size,), mesh_dim_names=("fsdp",))
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[plan.precision]
    kwargs = {"mesh": mesh, "reshard_after_forward": plan.reshard_after_forward,
              "mp_policy": MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)}
    if plan.cpu_offload:
        kwargs["offload_policy"] = CPUOffloadPolicy()
    for name in sorted(names, key=lambda x: x.count("."), reverse=True):
        fully_shard(modules[name], **kwargs)
    fully_shard(model, **kwargs)
    return model
