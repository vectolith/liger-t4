---
license: bsd-2-clause
---

# liger-t4

Liger-style Triton kernels aimed at Turing-class GPUs (Tesla T4 / sm_75) in fp16.
Forked from [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (BSD-2-Clause).

Three fusions:

| function | what it avoids |
|---|---|
| `fused_rms_norm(x, w, eps)` | two full passes over the activation + fp32 intermediate |
| `fused_swiglu(x)` | materialising the `[tokens, 2*inter]` gate/up tensor, twice |
| `chunked_linear_cross_entropy(h, w, labels)` | materialising `[tokens, vocab]` logits (~1 GB at 8k vocab) |

## Install (from the Hub, once published)

```python
from kernels import get_kernel
liger_t4 = get_kernel("vectolith/liger-t4", version=1)   # or "vectolith-labs/liger-t4"
liger_t4.fused_rms_norm(x, w, 1e-6)
```

## Install (from source)

```bash
git clone https://github.com/vectolith/liger-t4 && cd liger-t4
pip install -e torch-ext/     # or just put torch-ext on PYTHONPATH
```

## Test status

```
TRITON_INTERPRET=1 pytest tests/ -q   ->  7 passed
```

That is Triton **interpreter mode on CPU**: it proves the maths and the
autograd wiring, not that the kernels compile or are fast on sm_75.
Run `notebooks/liger_t4_t4_check.ipynb` on a real T4 for numbers.

## Not included

FlashAttention, SageAttention and anything requiring Ampere+ tensor-core
paths: they do not run on sm_75. Use Liger's upstream package on A100/H100.
