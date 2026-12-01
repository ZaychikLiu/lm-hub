"""CPU-validatable TorchXLA plans using 2D ('data', 'fsdp') SPMD mesh axes.

Pallas is opt-in kernel integration, not a substitute PyTorch execution device.
No XLA/JAX package is imported until runtime activation is explicitly requested.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import math


@dataclass(frozen=True)
class TPUPlan:
    num_devices: int = 1
    data_parallel: int = 1
    fsdp_parallel: int = 1
    global_batch_size: int = 1
    seq_len: int = 128
    precision: str = "fp32"
    kernel: str = "torch_xla"
    gradient_accumulation_steps: int = 1

    @property
    def mesh_shape(self) -> tuple[int, int]:
        return self.data_parallel, self.fsdp_parallel

    @property
    def global_batch_tokens(self) -> int:
        return self.global_batch_size * self.seq_len * self.gradient_accumulation_steps


def validate_tpu_plan(plan: TPUPlan, config=None, protocol=None) -> dict:
    for name in ("num_devices", "data_parallel", "fsdp_parallel", "global_batch_size", "seq_len", "gradient_accumulation_steps"):
        value = getattr(plan, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if math.prod(plan.mesh_shape) != plan.num_devices:
        raise ValueError("data_parallel * fsdp_parallel must equal num_devices")
    if plan.global_batch_size % plan.num_devices:
        raise ValueError("global_batch_size must divide evenly across all mesh devices")
    if plan.precision not in ("fp32", "bf16"):
        raise ValueError("TPU precision must be fp32 or bf16")
    if plan.kernel not in ("torch_xla", "pallas"):
        raise ValueError("kernel must be torch_xla or pallas")
    if config is not None:
        config.validate()
        if config.seq_len != plan.seq_len:
            raise ValueError("config and TPU plan sequence lengths differ")
        if config.precision_sim != plan.precision:
            raise ValueError("config precision_sim and TPU plan precision differ")
    if protocol is not None:
        if protocol.seq_len != plan.seq_len or protocol.global_batch_tokens != plan.global_batch_tokens:
            raise ValueError("TPU plan changes frozen protocol token batch or sequence length")
        if protocol.precision != plan.precision:
            raise ValueError("TPU precision differs from frozen protocol")
        if config is not None and protocol.vocab_size != config.vocab_size:
            raise ValueError("config vocabulary differs from frozen protocol")
    return {"valid": True, "dry_run": True, "plan": asdict(plan),
            "mesh_shape": plan.mesh_shape, "mesh_axes": ("data", "fsdp"),
            "batch_partition_spec": (("data", "fsdp"), None),
            "global_batch_tokens": plan.global_batch_tokens,
            "loss_dtype": "fp32", "state_dtype": "fp32"}


def build_tpu_plan(config=None, protocol=None, **kwargs) -> TPUPlan:
    if config is not None:
        kwargs.setdefault("seq_len", config.seq_len)
        kwargs.setdefault("precision", config.precision_sim)
    plan = TPUPlan(**kwargs)
    validate_tpu_plan(plan, config, protocol)
    return plan


def batch_sharding_spec(ndim: int = 2) -> tuple:
    if isinstance(ndim, bool) or not isinstance(ndim, int) or ndim < 1:
        raise ValueError("a batch tensor must have at least one dimension")
    return (("data", "fsdp"),) + (None,) * (ndim - 1)


def parameter_sharding_spec(shape, plan: TPUPlan) -> tuple:
    """Replicate vectors; prefer dimension zero then one for matrix FSDP."""
    validate_tpu_plan(plan)
    dims = tuple(shape)
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in dims):
        raise ValueError("shape dimensions must be nonnegative integers")
    spec = [None] * len(dims)
    if len(dims) >= 2 and plan.fsdp_parallel > 1:
        for dim in (0, 1):
            if dims[dim] > 0 and dims[dim] % plan.fsdp_parallel == 0:
                spec[dim] = "fsdp"
                break
    return tuple(spec)


def initialize_tpu(plan: TPUPlan, *, dry_run: bool = False) -> dict:
    report = validate_tpu_plan(plan)
    if dry_run:
        return report
    try:
        xr = importlib.import_module("torch_xla.runtime")
        xs = importlib.import_module("torch_xla.distributed.spmd")
        xm = importlib.import_module("torch_xla.core.xla_model")
    except (ImportError, OSError) as exc:
        raise ImportError("TPU execution requires a compatible torch_xla installation") from exc
    # Must precede XLA device/tensor creation and runtime device enumeration.
    is_spmd = getattr(xr, "is_spmd", None)
    if not (callable(is_spmd) and is_spmd()):
        xr.use_spmd()
    if callable(is_spmd) and not is_spmd():
        raise RuntimeError("TorchXLA SPMD mode could not be enabled after runtime initialization")
    if xr.device_type() != "TPU":
        raise RuntimeError("tpu_xla requested but TorchXLA runtime is not TPU")
    count = xr.global_runtime_device_count()
    if count != plan.num_devices:
        raise RuntimeError(f"TPU plan expects {plan.num_devices} devices, runtime reports {count}")
    import numpy as np
    mesh = xs.Mesh(np.arange(count), plan.mesh_shape, ("data", "fsdp"))
    pallas = None
    if plan.kernel == "pallas":
        try:
            pallas = {"pallas": importlib.import_module("jax.experimental.pallas"),
                      "xla_bridge": importlib.import_module("torch_xla.experimental.custom_kernel")}
        except (ImportError, OSError) as exc:
            raise ImportError("Pallas requires JAX Pallas and TorchXLA custom_kernel integration") from exc
    return {"plan": plan, "device": xm.xla_device(), "mesh": mesh,
            "sharding": xs, "xla_model": xm, "pallas": pallas, "dry_run": False}


def shard_tensor(tensor, runtime: dict, *, is_batch: bool = False):
    """Move a tensor (updating nn.Parameter in-place) and immediately annotate GSPMD."""
    if runtime.get("dry_run"):
        raise ValueError("shard_tensor requires an activated TPU runtime")
    plan = runtime["plan"]
    spec = batch_sharding_spec(tensor.ndim) if is_batch else parameter_sharding_spec(tensor.shape, plan)
    if is_batch and tensor.shape[0] % plan.num_devices:
        raise ValueError("batch dimension must divide across the TPU mesh")
    import torch
    if isinstance(tensor, torch.nn.Parameter):
        if tensor.device != runtime["device"]:
            tensor.data = tensor.data.to(runtime["device"])
        runtime["sharding"].mark_sharding(tensor, runtime["mesh"], spec)
        return tensor
    moved = tensor if tensor.device == runtime["device"] else tensor.to(runtime["device"])
    runtime["sharding"].mark_sharding(moved, runtime["mesh"], spec)
    return moved


def optimizer_step(optimizer, runtime: dict) -> None:
    """Commit one SPMD step after caller's FP32 loss and backward pass.

    XLA's SPMD compiler inserts collectives; do not additionally invoke the
    replicated-mode xm.optimizer_step gradient reduction path.
    """
    if runtime.get("dry_run"):
        raise ValueError("optimizer_step requires an activated TPU runtime")
    optimizer.step()
    runtime["xla_model"].mark_step()
