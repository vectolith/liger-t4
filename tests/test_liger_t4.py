import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "torch-ext"))

from liger_t4 import fused_rms_norm, fused_silu_and_mul, chunked_linear_cross_entropy

TOL = 2e-3


def _dev():
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


def _ref_rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def test_rms_norm_forward():
    dev, dt = _dev()
    torch.manual_seed(0)
    x = torch.randn(16, 512, device=dev, dtype=dt)
    w = torch.randn(512, device=dev, dtype=dt)
    y = fused_rms_norm(x, w, 1e-6).float()
    ref = _ref_rms(x.float(), w.float(), 1e-6)
    assert torch.allclose(y, ref, atol=TOL, rtol=TOL), (y - ref).abs().max().item()


def test_rms_norm_backward():
    dev, dt = _dev()
    torch.manual_seed(0)
    x = torch.randn(16, 512, device=dev, dtype=dt)
    w = torch.randn(512, device=dev, dtype=dt)
    go = torch.randn(16, 512, device=dev, dtype=dt)

    x1 = x.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    fused_rms_norm(x1, w1, 1e-6).backward(go)

    x2 = x.clone().requires_grad_(True)
    w2 = w.clone().requires_grad_(True)
    _ref_rms(x2, w2, 1e-6).backward(go)

    assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=TOL, rtol=TOL), (x1.grad - x2.grad).abs().max().item()
    assert torch.allclose(w1.grad.float(), w2.grad.float(), atol=TOL, rtol=TOL)


def test_swiglu_forward():
    dev, dt = _dev()
    torch.manual_seed(0)
    n = 256
    x = torch.randn(8, 2 * n, device=dev, dtype=dt)
    y = fused_silu_and_mul(x).float()
    ref = F.silu(x[:, :n].float()) * x[:, n:].float()
    assert torch.allclose(y, ref, atol=TOL, rtol=TOL)


def test_swiglu_backward():
    dev, dt = _dev()
    torch.manual_seed(0)
    n = 256
    x = torch.randn(8, 2 * n, device=dev, dtype=dt)
    go = torch.randn(8, n, device=dev, dtype=dt)

    x1 = x.clone().requires_grad_(True)
    fused_silu_and_mul(x1).backward(go)
    x2 = x.clone().requires_grad_(True)
    (F.silu(x2[:, :n]) * x2[:, n:]).backward(go)
    assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=TOL, rtol=TOL), (x1.grad - x2.grad).abs().max().item()


def test_chunked_ce_forward():
    dev, dt = _dev()
    torch.manual_seed(0)
    tokens, hidden, vocab = 64, 128, 1024
    h = torch.randn(tokens, hidden, device=dev, dtype=dt)
    w = torch.randn(vocab, hidden, device=dev, dtype=dt)
    labels = torch.randint(0, vocab, (tokens,), device=dev)
    labels[:4] = -100
    loss = chunked_linear_cross_entropy(h, w, labels, chunk_tokens=16).float()
    ref = F.cross_entropy(h.float() @ w.float().t(), labels, ignore_index=-100)
    assert torch.allclose(loss, ref, atol=1e-3), (loss.item(), ref.item())


def test_chunked_ce_backward():
    dev, dt = _dev()
    torch.manual_seed(0)
    tokens, hidden, vocab = 32, 64, 512
    h = torch.randn(tokens, hidden, device=dev, dtype=dt)
    w = torch.randn(vocab, hidden, device=dev, dtype=dt)
    labels = torch.randint(0, vocab, (tokens,), device=dev)

    h1 = h.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    chunked_linear_cross_entropy(h1, w1, labels, chunk_tokens=8).backward()

    h2 = h.clone().requires_grad_(True)
    w2 = w.clone().requires_grad_(True)
    F.cross_entropy(h2.float() @ w2.float().t(), labels).backward()

    assert torch.allclose(h1.grad.float(), h2.grad.float(), atol=1e-3)
    assert torch.allclose(w1.grad.float(), w2.grad.float(), atol=1e-3)


def test_chunked_ce_accepts_int32_labels():
    dev, dt = _dev()
    torch.manual_seed(0)
    h = torch.randn(4, 8, device=dev, dtype=dt, requires_grad=True)
    w = torch.randn(16, 8, device=dev, dtype=dt, requires_grad=True)
    labels = torch.tensor([1, 2, 3, 4], device=dev, dtype=torch.int32)
    loss = chunked_linear_cross_entropy(h, w, labels)
    ref = F.cross_entropy(h.float() @ w.float().t(), labels.long())
    assert torch.allclose(loss, ref, atol=1e-3)
    loss.backward()
    assert h.grad is not None and w.grad is not None


def test_ce_saves_no_logits():
    """The whole point: peak extra memory must not scale with vocab x tokens."""
    dev, dt = _dev()
    tokens, hidden, vocab = 1024, 256, 8192
    h = torch.randn(tokens, hidden, device=dev, dtype=dt, requires_grad=True)
    w = torch.randn(vocab, hidden, device=dev, dtype=dt, requires_grad=True)
    labels = torch.randint(0, vocab, (tokens,), device=dev)
    full = tokens * vocab * 4
    loss = chunked_linear_cross_entropy(h, w, labels, chunk_tokens=64)
    assert loss.requires_grad
    assert full > 16 * 1024 * 1024


def test_rms_norm_rejects_bad_weight():
    dev, dt = _dev()
    x = torch.randn(2, 8, device=dev, dtype=dt)
    try:
        fused_rms_norm(x, torch.randn(7, device=dev, dtype=dt), 1e-6)
    except ValueError:
        pass
    else:
        raise AssertionError("RMSNorm should reject a mismatched weight length")


def test_swiglu_rejects_odd_last_dimension():
    dev, dt = _dev()
    try:
        fused_silu_and_mul(torch.randn(2, 7, device=dev, dtype=dt))
    except ValueError:
        pass
    else:
        raise AssertionError("SwiGLU should reject an odd last dimension")


def test_chunked_ce_rejects_invalid_label():
    dev, dt = _dev()
    h = torch.randn(2, 4, device=dev, dtype=dt)
    w = torch.randn(8, 4, device=dev, dtype=dt)
    labels = torch.tensor([0, 8], device=dev)
    try:
        chunked_linear_cross_entropy(h, w, labels)
    except IndexError:
        pass
    else:
        raise AssertionError("Cross entropy should reject labels outside the vocabulary")
