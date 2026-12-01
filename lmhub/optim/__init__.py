"""Optimizers, low-precision simulation, and training health diagnostics."""
from .optimizers import (Muon, CautiousAdamW, HyperballOptimizer,
                         HybridOptimizer, newton_schulz_5, apply_qk_clip,
                         build_optimizer)
from .precision import (stochastic_round, fast_hadamard_transform,
                        quantize_dequantize, measure_precision_distortion)
from .telemetry import compute_effective_rank, InternalHealthMonitor
from .parity import (compute_logit_parity, check_chunk_vs_recurrent_parity,
                     check_batch_invariance, run_parity_suite)

__all__ = ['Muon', 'CautiousAdamW', 'HyperballOptimizer', 'HybridOptimizer',
           'newton_schulz_5', 'apply_qk_clip', 'build_optimizer',
           'stochastic_round', 'fast_hadamard_transform', 'quantize_dequantize',
           'measure_precision_distortion', 'compute_effective_rank',
           'InternalHealthMonitor', 'compute_logit_parity',
           'check_chunk_vs_recurrent_parity', 'check_batch_invariance',
           'run_parity_suite']

from .optimizers import (streaming_power_iter_msign, apply_mclip, Lion, SOAP, Dion,
                         MARS, SSO, ScheduleFreeAdamW, GaLoreOptimizer,
                         WSMCheckpointMerger)
from .precision import apply_2_4_sparsity, check_odo_precision
from .telemetry import (differentiable_lse_aux_loss,
                        detect_softmax_collapse_and_cancellation)
from .forensics import extract_spectral_signature, compare_model_lineage

__all__ += ['streaming_power_iter_msign', 'apply_mclip', 'Lion', 'SOAP', 'Dion',
            'MARS', 'SSO', 'ScheduleFreeAdamW', 'GaLoreOptimizer',
            'WSMCheckpointMerger', 'apply_2_4_sparsity', 'check_odo_precision',
            'differentiable_lse_aux_loss', 'detect_softmax_collapse_and_cancellation',
            'extract_spectral_signature', 'compare_model_lineage']

from .precision import (rht_protected_reduce, quantize_v_causal_prefix,
                        check_v_quant_causality_leak)
from .telemetry import (accumulate_varlen_token_loss,
                        check_attention_key_shift_invariance, stable_distill_ce_loss)

__all__ += ['rht_protected_reduce', 'quantize_v_causal_prefix',
            'check_v_quant_causality_leak', 'accumulate_varlen_token_loss',
            'check_attention_key_shift_invariance', 'stable_distill_ce_loss']

from .optimizers import (spectral_map_update, apply_radial_brake,
                         muon_momentum_schedule, ScheduledMuon, TransportMuon,
                         MuonR, PolarAdamW, Scion, Echelon, AdamAtan2,
                         stiefel_tangent_projection)

__all__ += ['spectral_map_update', 'apply_radial_brake', 'muon_momentum_schedule',
            'ScheduledMuon', 'TransportMuon', 'MuonR', 'PolarAdamW', 'Scion',
            'Echelon', 'AdamAtan2', 'stiefel_tangent_projection']

from .optimizers import (Anvil, StreamingMuon, msign, ANVIL_MAPS,
                         stiefel_tangent_projection_analytic, stiefel_retract,
                         PSGDKron, Shampoo, NewtonMuon, polar_express_msign,
                         SUPPORTED_OPTIMIZERS, MuonClip, CautiousMuon, AdEMAMix,
                         MuonH, Pion)
from .precision import (quantize_kv_cache, measure_kv_quant_distortion,
                        quantize_int_group, simulate_ptq_linear,
                        eval_quantized_model, precision_sim_context)
from .telemetry import SpikeForensicsTracker

__all__ += ["Anvil", "StreamingMuon", "msign", "ANVIL_MAPS",
            "stiefel_tangent_projection_analytic", "stiefel_retract",
            "PSGDKron", "Shampoo", "NewtonMuon", "polar_express_msign",
            "SUPPORTED_OPTIMIZERS", "MuonClip", "CautiousMuon", "AdEMAMix",
            "MuonH", "Pion",
            "quantize_kv_cache", "measure_kv_quant_distortion",
            "quantize_int_group", "simulate_ptq_linear",
            "eval_quantized_model", "precision_sim_context",
            "SpikeForensicsTracker"]
