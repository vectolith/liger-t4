# Copyright 2024 LinkedIn Corporation (Liger-Kernel) -- BSD-2-Clause.
# Copyright 2026 Vectolith.
"""liger-t4: Turing/T4-safe fused kernels, derived from Liger-Kernel.

    from liger_t4 import fused_rms_norm, fused_silu_and_mul, chunked_linear_cross_entropy
"""

from .rms_norm import fused_rms_norm, rms_norm_forward
from .swiglu import fused_silu_and_mul, silu_and_mul
from .cross_entropy import chunked_linear_cross_entropy, ChunkedLinearCrossEntropy

__all__ = [
    "fused_rms_norm",
    "rms_norm_forward",
    "fused_silu_and_mul",
    "silu_and_mul",
    "chunked_linear_cross_entropy",
    "ChunkedLinearCrossEntropy",
]

# Convenience alias: fused_swiglu(x) == fused_silu_and_mul(x)
fused_swiglu = fused_silu_and_mul

__version__ = "0.1.0"
