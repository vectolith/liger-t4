# Attribution

This package is a fork of Triton kernel code from Liger-Kernel:

  https://github.com/linkedin/Liger-Kernel
  Copyright 2024 LinkedIn Corporation
  Licensed under the BSD 2-Clause License (see LICENSE)

Files derived from Liger-Kernel:
  torch-ext/liger_t4/rms_norm.py      <- src/liger_kernel/ops/rms_norm.py
  torch-ext/liger_t4/swiglu.py        <- src/liger_kernel/ops/swiglu.py

Files written for this package:
  torch-ext/liger_t4/cross_entropy.py  (chunked torch implementation, no Liger code)
  tests/test_liger_t4.py
  build.toml, flake.nix, README.md

Modifications by Vectolith, 2026:
  - Turing (sm_75 / T4) targeting, fp16-first numerics
  - reduced MAX_FUSED_DIM to 8192 so T4's 64 KB shared-memory budget is respected
  - SwiGLU backward reshape fixed to return the input (not output) shape
  - cross entropy implemented without Liger's Triton chunk kernel
