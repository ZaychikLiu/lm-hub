"""Explicit, lazy runtime backend selection; package presence is not readiness."""
from __future__ import annotations

from dataclasses import dataclass, replace
import importlib
import importlib.util
import warnings


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    device_type: str
    available: bool = False
    distributed: bool = False
    varlen: bool = False
    optional_packages: tuple[str, ...] = ()
    reason: str = "not probed"
    requested: str = ""
    fallback_from: str | None = None


BACKEND_TABLE = {
    "reference_cpu": BackendCapabilities("reference_cpu", "cpu"),
    "mps": BackendCapabilities("mps", "mps"),
    "cuda_torch": BackendCapabilities("cuda_torch", "cuda", distributed=True),
    "cuda_flash_attn": BackendCapabilities("cuda_flash_attn", "cuda", distributed=True,
                                            varlen=True, optional_packages=("flash_attn",)),
    "cuda_linear_triton": BackendCapabilities("cuda_linear_triton", "cuda", distributed=True,
                                            varlen=True, optional_packages=("triton",)),
    "tpu_xla": BackendCapabilities("tpu_xla", "xla", distributed=True,
                                   optional_packages=("torch_xla",)),
}


def package_available(name: str) -> bool:
    """Check discovery only, without importing a potentially heavy package."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def probe_backend(name: str) -> BackendCapabilities:
    if name not in BACKEND_TABLE:
        raise ValueError(f"Unknown backend {name!r}; choose {tuple(BACKEND_TABLE)}")
    capability = BACKEND_TABLE[name]
    try:
        import torch
        if capability.device_type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device unavailable")
        if name == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS device unavailable")
        for package in capability.optional_packages:
            if not package_available(package):
                raise ImportError(f"optional package {package!r} is absent")
            importlib.import_module(package)  # Also detect ABI / driver import errors.
        if name == "tpu_xla":
            xr = importlib.import_module("torch_xla.runtime")
            if xr.device_type() != "TPU" or xr.global_runtime_device_count() < 1:
                raise RuntimeError("TorchXLA has no TPU runtime devices")
        return replace(capability, available=True, reason="runtime probe passed")
    except Exception as exc:
        return replace(capability, available=False, reason=f"{type(exc).__name__}: {exc}")


def resolve_backend(requested: str = "auto", formal: bool = False) -> BackendCapabilities:
    """Resolve hardware readiness, not model kernel compatibility or dispatch.

    Explicit unavailable backends raise in formal mode. Exploratory fallback is
    recorded and warned; callers must still wire the selected kernel into models.
    """
    name = {"reference": "reference_cpu", "cpu": "reference_cpu", "cuda": "cuda_torch"}.get(requested, requested)
    if name != "auto":
        result = probe_backend(name)
        if result.available:
            return replace(result, requested=requested)
        if formal:
            raise RuntimeError(f"Required backend {requested!r} unavailable: {result.reason}")
        warnings.warn(f"Backend {requested!r} unavailable ({result.reason}); using reference_cpu", RuntimeWarning, stacklevel=2)
        fallback = probe_backend("reference_cpu")
        if not fallback.available:
            raise RuntimeError(fallback.reason)
        return replace(fallback, requested=requested, fallback_from=requested)
    # Auto never selects an optional model kernel merely because it is installed.
    for candidate in ("cuda_torch", "mps", "reference_cpu"):
        result = probe_backend(candidate)
        if result.available:
            return replace(result, requested=requested)
    raise RuntimeError("No usable PyTorch backend")


def select_verified_backend(candidates, reference_fn, test_inputs, atol=1e-4):
    """Return the first candidate matching reference on EVERY supplied case.

    Candidates are callables (or a name-to-callable mapping), in preference
    order. Each test case is positional-argument tuple, keyword-argument dict,
    or one tensor. Rejected candidates warn with reasons; all failures raise.
    This is a correctness gate, not a claim of optimal runtime performance.
    """
    import copy
    import math
    import torch
    if not math.isfinite(atol) or atol < 0:
        raise ValueError('atol must be finite and nonnegative')
    cases = list(test_inputs)
    if not cases:
        raise ValueError('At least one verification case is required')
    def invoke(fn, case):
        case = copy.deepcopy(case)
        if isinstance(case, dict):
            return fn(**case)
        return fn(*case) if isinstance(case, tuple) else fn(case)
    def equal(actual, expected):
        if isinstance(expected, torch.Tensor):
            if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
                    or actual.dtype != expected.dtype):
                return False
            if actual.is_floating_point() or actual.is_complex():
                return bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()
                            and torch.allclose(actual.to(expected), expected, atol=atol, rtol=0))
            return torch.equal(actual.to(expected.device), expected)
        if isinstance(expected, dict):
            return isinstance(actual, dict) and actual.keys() == expected.keys() and all(equal(actual[k], v) for k, v in expected.items())
        if isinstance(expected, (tuple, list)):
            return isinstance(actual, type(expected)) and len(actual) == len(expected) and all(equal(a, b) for a, b in zip(actual, expected))
        if isinstance(expected, float):
            return isinstance(actual, (int, float)) and math.isfinite(actual) and math.isfinite(expected) and abs(actual - expected) <= atol
        return actual == expected
    # Independent cloned inputs prevent a mutating candidate changing its test.
    with torch.no_grad():
        references = [invoke(reference_fn, case) for case in cases]
        entries = candidates.items() if isinstance(candidates, dict) else ((getattr(fn, '__name__', repr(fn)), fn) for fn in candidates)
        failures = []
        for name, fn in entries:
            try:
                for i, (case, expected) in enumerate(zip(cases, references)):
                    if not equal(invoke(fn, case), expected):
                        raise ValueError(f'output mismatch in case {i}')
                return fn
            except Exception as exc:
                reason = f'{name}: {type(exc).__name__}: {exc}'
                failures.append(reason)
                warnings.warn(f'Backend rejected: {reason}', RuntimeWarning, stacklevel=2)
    raise RuntimeError('No candidate passed verification: ' + '; '.join(failures))
