# Copyright 2024 LinkedIn Corporation (Liger-Kernel) -- BSD-2-Clause.
# Modified for Turing/T4 (fp16) by Vectolith, 2026.
"""Fused RMSNorm forward + backward in Triton (RMSNorm without mean-centering).

Same math as Liger's RMSNorm kernel:
    y = x * rsqrt(mean(x^2) + eps) * w
"""

import torch
import triton
import triton.language as tl

MAX_FUSED_DIM = 8192


def _validate_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> int:
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("liger_t4.rms_norm: x and weight must be tensors")
    if x.ndim == 0:
        raise ValueError("liger_t4.rms_norm: x must have at least one dimension")
    if weight.ndim != 1:
        raise ValueError("liger_t4.rms_norm: weight must be a 1D tensor")
    if weight.shape[0] != x.shape[-1]:
        raise ValueError(
            "liger_t4.rms_norm: weight length must match x's last dimension "
            f"({weight.shape[0]} != {x.shape[-1]})"
        )
    if x.device != weight.device:
        raise ValueError("liger_t4.rms_norm: x and weight must be on the same device")
    if not x.is_floating_point() or not weight.is_floating_point():
        raise TypeError("liger_t4.rms_norm: x and weight must be floating point")
    if eps <= 0:
        raise ValueError("liger_t4.rms_norm: eps must be positive")
    return x.shape[-1]


@triton.jit
def _rms_norm_fwd(X, Y, W, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rrms = 1.0 / tl.sqrt(var + eps)
    y = x * rrms * w
    tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _rms_norm_bwd_dx(X, DY, W, stride, DX, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rrms = 1.0 / tl.sqrt(var + eps)
    xhat = x * rrms
    g = dy * w
    c = tl.sum(g * xhat, axis=0) / N
    dx = rrms * (g - xhat * c)
    tl.store(DX + row * stride + cols, dx.to(DX.dtype.element_ty), mask=mask)


@triton.jit
def _rms_norm_bwd_dw(X, DY, DW, stride, M, N, eps, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in range(0, M, BLOCK_M):
        rows = i + tl.arange(0, BLOCK_M)
        rmask = rows < M
        offs = rows[:, None] * stride + cols[None, :]
        m2 = rmask[:, None] & mask[None, :]
        x = tl.load(X + offs, mask=m2, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=m2, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=1) / N
        rrms = 1.0 / tl.sqrt(var + eps)
        xhat = x * rrms[:, None]
        acc += tl.sum(dy * xhat, axis=0)
    tl.store(DW + cols, acc.to(DW.dtype.element_ty), mask=mask)


def _block(n):
    b = triton.next_power_of_2(n)
    if b > MAX_FUSED_DIM:
        raise RuntimeError("liger_t4: hidden size needs BLOCK=" + str(b) + " > MAX_FUSED_DIM")
    return b


def rms_norm_forward(x, weight, eps=1e-6):
    n = _validate_rms_norm(x, weight, eps)
    shape = x.shape
    x2 = x.contiguous().view(-1, n)
    y = torch.empty_like(x2)
    _rms_norm_fwd[(x2.shape[0],)](x2, y, weight, x2.stride(0), n, eps, BLOCK=_block(n))
    return y.view(shape)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        n = _validate_rms_norm(x, weight, eps)
        shape = x.shape
        x2 = x.contiguous().view(-1, n)
        m = x2.shape[0]
        y = torch.empty_like(x2)
        _rms_norm_fwd[(m,)](x2, y, weight, x2.stride(0), n, eps, BLOCK=_block(n))
        ctx.save_for_backward(x2, weight)
        ctx.eps = eps
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight = ctx.saved_tensors
        n = x2.shape[-1]
        m = x2.shape[0]
        dy2 = dy.contiguous().view(-1, n)
        dx = torch.empty_like(x2)
        dw = torch.zeros_like(weight, dtype=torch.float32)
        _rms_norm_bwd_dx[(m,)](x2, dy2, weight, x2.stride(0), dx, n, ctx.eps, BLOCK=_block(n))
        bn = min(1024, triton.next_power_of_2(n))
        _rms_norm_bwd_dw[(triton.cdiv(n, bn),)](x2, dy2, dw, x2.stride(0), m, n, ctx.eps, BLOCK_M=64, BLOCK_N=bn)
        return dx.view(dy.shape), dw.to(weight.dtype), None


def fused_rms_norm(x, weight, eps=1e-6):
    """Autograd-aware RMSNorm used in training."""
    return _RMSNorm.apply(x, weight, eps)
