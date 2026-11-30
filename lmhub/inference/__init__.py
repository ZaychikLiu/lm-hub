"""Reference inference mechanisms for ModularLM."""
from .decoding import (
    RadixPrefixCache, batch_invariant_linear_reduce, sample_deterministic_fp64,
    ConstrainedMaskDecoder, mtp_speculative_verify, LatentReasoningController,
)

__all__ = [
    'RadixPrefixCache', 'batch_invariant_linear_reduce', 'sample_deterministic_fp64',
    'ConstrainedMaskDecoder', 'mtp_speculative_verify', 'LatentReasoningController',
]

from .decoding import (stochastic_speculative_verify, jacobi_parallel_decode, streamed_gumbel_argmax)

__all__ += ['stochastic_speculative_verify', 'jacobi_parallel_decode', 'streamed_gumbel_argmax']
