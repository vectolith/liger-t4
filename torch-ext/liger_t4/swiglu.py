# Copyright 2024 LinkedIn Corporation (Liger-Kernel) -- BSD-2-Clause.
# Modified for Turing/T4 (fp16) by Vectolith, 2026.
"""Fused SwiGLU: out = silu(a) * b, with a = x[..., :N], b = x[..., N:2N]."""

import torch
import triton
import triton.language as tl

MAX_FUSED_DIM = 8192


def _validate_silu_and_mul(x: torch.Tensor) -> int:
    if not isinstance(x, torch.Tensor):
        raise TypeError("liger_t4.swiglu: x must be a tensor")
    if x.ndim == 0:
        raise ValueError("liger_t4.swiglu: x must have at least one dimension")
    if x.shape[-1] == 0 or x.shape[-1] % 2 != 0:
        raise ValueError(
            "liger_t4.swiglu: x's last dimension must be a positive multiple of 2"
        )
    if not x.is_floating_point():
        raise TypeError("liger_t4.swiglu: x must be floating point")
    return x.shape[-1] // 2


@triton.jit
def _silu_and_mul_fwd(X, Y, sx, sy, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    a = tl.load(X + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(X + row * sx + N + cols, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-a))
    out = a * sig * b
    tl.store(Y + row * sy + cols, out.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _silu_and_mul_bwd(X, DY, DX, sx, sy, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    a = tl.load(X + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(X + row * sx + N + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + row * sy + cols, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-a))
    silu = a * sig
    da = dy * b * (sig * (1.0 + a * (1.0 - sig)))
    db = dy * silu
    dt = DX.dtype.element_ty
    tl.store(DX + row * sx + cols, da.to(dt), mask=mask)
    tl.store(DX + row * sx + N + cols, db.to(dt), mask=mask)


def _block(n):
    b = triton.next_power_of_2(n)
    if b > MAX_FUSED_DIM:
        raise RuntimeError("liger_t4: intermediate size needs BLOCK=" + str(b) + " > MAX_FUSED_DIM")
    return b


def silu_and_mul(x):
    """Forward only. x: (..., 2N)."""
    n = _validate_silu_and_mul(x)
    shape = x.shape
    x2 = x.contiguous().view(-1, 2 * n)
    out = torch.empty((x2.shape[0], n), dtype=x.dtype, device=x.device)
    _silu_and_mul_fwd[(x2.shape[0],)](x2, out, x2.stride(0), out.stride(0), n, BLOCK=_block(n))
    return out.view(*shape[:-1], n)


class _SiluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        n = _validate_silu_and_mul(x)
        shape = x.shape
        x2 = x.contiguous().view(-1, 2 * n)
        out = torch.empty((x2.shape[0], n), dtype=x.dtype, device=x.device)
        _silu_and_mul_fwd[(x2.shape[0],)](x2, out, x2.stride(0), out.stride(0), n, BLOCK=_block(n))
        ctx.save_for_backward(x2)
        ctx.input_shape = shape
        return out.view(*shape[:-1], n)

    @staticmethod
    def backward(ctx, dy):
        (x2,) = ctx.saved_tensors
        n = x2.shape[-1] // 2
        dy2 = dy.contiguous().view(-1, n)
        dx = torch.empty_like(x2)
        _silu_and_mul_bwd[(x2.shape[0],)](x2, dy2, dx, x2.stride(0), dy2.stride(0), n, BLOCK=_block(n))
        return dx.view(ctx.input_shape)


def fused_silu_and_mul(x):
    """Autograd-aware SwiGLU used in training."""
    return _SiluAndMul.apply(x)
