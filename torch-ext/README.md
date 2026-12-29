# liger-t4 Python package

This directory contains the installable `liger-t4` package: Triton RMSNorm and
SwiGLU kernels plus chunked linear cross-entropy for Turing-class NVIDIA GPUs.

Install from the repository root:

```sh
python -m pip install ./torch-ext
```

Public functions:

- `fused_rms_norm(x, weight, eps)`
- `fused_silu_and_mul(x)`
- `chunked_linear_cross_entropy(hidden, weight, labels, ...)`

Runtime requirements are PyTorch 2.1 or newer and Triton 2.1 or newer.
The repository-level README documents the CPU interpreter test path and the
separate requirement for real T4 hardware validation.
