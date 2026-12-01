"""CPU-only analytical hardware, cache, roofline, and serving tools."""
from .hardware import HARDWARE_CATALOG, HardwareSpec
from .kv_cache import ArchMemoryProfile, compute_cache_bytes, sweep_kv_wall
from .roofline import analyze_roofline, linear_vs_full_crossover
from .serving import simulate_pd_disaggregation, simulate_speculative_decoding
from .parallelism import plan_3d_parallelism
from .throughput import benchmark_model_throughput

__all__ = [
    "HardwareSpec", "HARDWARE_CATALOG", "ArchMemoryProfile", "compute_cache_bytes",
    "sweep_kv_wall", "analyze_roofline", "linear_vs_full_crossover",
    "simulate_speculative_decoding", "simulate_pd_disaggregation", "plan_3d_parallelism",
    "benchmark_model_throughput",
]
