# Copyright 2024 LinkedIn Corporation (Liger-Kernel) -- BSD-2-Clause.
# Rewritten as vocab/token-chunked torch for Turing/T4 by Vectolith, 2026.
"""Memory-lean linear cross entropy.

Liger's version fuses the projection and the CE loss in one Triton kernel.
On a T4 there is no spare SM budget for that, but the memory problem is the
same: materialising logits of shape [tokens, vocab] costs
    tokens * vocab * 2 bytes   (fp16)
which is 4.6 GB for 16384 tokens and a 151936-token vocabulary.

This version keeps the exact same numbers but never holds more than
chunk_tokens rows of logits at a time, and never stores the logits at all:
forward keeps only a per-token logsumexp, backward recomputes the chunk.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

__all__ = ["chunked_linear_cross_entropy", "ChunkedLinearCrossEntropy"]


def _chunk_rows(n_tokens: int, vocab: float, budget_bytes: int = 64 << 20) -> int:
    per_row = max(1.0, vocab * 4.0)  # fp32 logits row
    return max(1, min(n_tokens, int(budget_bytes / per_row)))


class _ChunkedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, ignore_index, reduction, chunk_tokens):
        n_tokens, hidden_dim = hidden.shape
        vocab = weight.shape[0]
        chunk = chunk_tokens or _chunk_rows(n_tokens, vocab)
        lse = torch.empty(n_tokens, dtype=torch.float32, device=hidden.device)
        target = torch.zeros(n_tokens, dtype=torch.float32, device=hidden.device)
        wT = weight.t()
        for start in range(0, n_tokens, chunk):
            end = min(start + chunk, n_tokens)
            logits = hidden[start:end].float() @ wT
            m = logits.max(dim=1).values
            s = (logits - m[:, None]).exp().sum(dim=1)
            lse[start:end] = m + s.log()
            y = labels[start:end]
            valid = y != ignore_index
            if valid.any():
                picked = logits.gather(1, y.clamp(min=0).unsqueeze(1)).squeeze(1)
                target[start:end] = torch.where(valid, picked, torch.zeros_like(picked))
        per_token = lse - target
        valid_mask = labels != ignore_index
        count = valid_mask.sum().clamp(min=1)
        if reduction == "sum":
            loss = (per_token * valid_mask).sum()
        else:
            loss = (per_token * valid_mask).sum() / count
        ctx.save_for_backward(hidden, weight, labels, lse)
        ctx.ignore_index = ignore_index
        ctx.reduction = reduction
        ctx.count = count
        ctx.chunk = chunk
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, labels, lse = ctx.saved_tensors
        n_tokens = hidden.shape[0]
        chunk = ctx.chunk
        scale = grad_out / ctx.count if ctx.reduction != "sum" else grad_out
        d_hidden = torch.empty_like(hidden)
        d_weight = torch.zeros_like(weight, dtype=torch.float32)
        wT = weight.t()
        for start in range(0, n_tokens, chunk):
            end = min(start + chunk, n_tokens)
            h = hidden[start:end].float()
            logits = h @ wT
            probs = (logits - lse[start:end, None]).exp()
            y = labels[start:end]
            valid = y != ctx.ignore_index
            if valid.any():
                idx = y.clamp(min=0)
                probs.scatter_add_(1, idx.unsqueeze(1), torch.full_like(idx.unsqueeze(1), -1.0, dtype=torch.float32))
                probs = torch.where(valid[:, None], probs, torch.zeros_like(probs))
            g = probs * scale
            d_hidden[start:end] = (g @ weight).to(hidden.dtype)
            d_weight += g.t() @ hidden[start:end].float()
        return d_hidden, d_weight.to(weight.dtype), None, None, None, None


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
    chunk_tokens: Optional[int] = None,
):
    """Cross entropy straight from hidden states and the lm_head, no [N, V] logits.

    hidden: (n_tokens, hidden_dim) fp16/bf16/fp32
    weight: (vocab, hidden_dim)  -- the lm_head weight
    labels: (n_tokens,) int64
    """
    if not isinstance(hidden, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("liger_t4.cross_entropy: hidden and weight must be tensors")
    if not isinstance(labels, torch.Tensor):
        raise TypeError("liger_t4.cross_entropy: labels must be a tensor")
    if hidden.ndim != 2:
        raise ValueError("liger_t4.cross_entropy: hidden must be 2D")
    if weight.ndim != 2:
        raise ValueError("liger_t4.cross_entropy: weight must be 2D")
    if labels.ndim != 1:
        raise ValueError("liger_t4.cross_entropy: labels must be 1D")
    if hidden.shape[0] != labels.shape[0]:
        raise ValueError(
            "liger_t4.cross_entropy: hidden and labels must have the same token count"
        )
    if hidden.shape[1] != weight.shape[1]:
        raise ValueError(
            "liger_t4.cross_entropy: hidden and weight hidden dimensions must match"
        )
    if hidden.device != weight.device or hidden.device != labels.device:
        raise ValueError("liger_t4.cross_entropy: inputs must be on the same device")
    if not hidden.is_floating_point() or not weight.is_floating_point():
        raise TypeError("liger_t4.cross_entropy: hidden and weight must be floating point")
    if labels.dtype not in (torch.int32, torch.int64):
        raise TypeError("liger_t4.cross_entropy: labels must have dtype int32 or int64")
    if reduction not in ("mean", "sum"):
        raise ValueError("liger_t4.cross_entropy: reduction must be 'mean' or 'sum'")
    if weight.shape[0] == 0:
        raise ValueError("liger_t4.cross_entropy: vocabulary must not be empty")
    if chunk_tokens is not None and (not isinstance(chunk_tokens, int) or chunk_tokens <= 0):
        raise ValueError("liger_t4.cross_entropy: chunk_tokens must be a positive integer")

    valid_labels = labels != ignore_index
    if valid_labels.any():
        valid_values = labels[valid_labels]
        if torch.any(valid_values < 0).item() or torch.any(valid_values >= weight.shape[0]).item():
            raise IndexError("liger_t4.cross_entropy: label is outside the vocabulary")

    hidden = hidden.contiguous()
    labels = labels.to(dtype=torch.long)
    return _ChunkedCE.apply(hidden, weight, labels, ignore_index, reduction, chunk_tokens)


ChunkedLinearCrossEntropy = chunked_linear_cross_entropy
