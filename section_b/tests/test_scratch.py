"""Tests for scratch.sdpa (run: pytest -q tests). Compared with torch's own implementation and by hand."""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratch import sdpa  # noqa: E402

torch.manual_seed(0)


def rand(b=2, h=3, sq=5, sk=5, d=8, dtype=torch.float32):
    return (torch.randn(b, h, sq, d, dtype=dtype), torch.randn(b, h, sk, d, dtype=dtype),
            torch.randn(b, h, sk, d, dtype=dtype))


def ref(q, k, v, causal=False, kpm=None):
    mask = None
    sq, sk = q.shape[-2], k.shape[-2]
    if causal or kpm is not None:
        allow = torch.ones(q.shape[0], 1, sq, sk, dtype=torch.bool)
        if causal:
            allow = allow & torch.tril(torch.ones(sq, sk, dtype=torch.bool))
        if kpm is not None:
            allow = allow & ~kpm[:, None, None, :]
        mask = allow
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def test_shape_and_plain():
    q, k, v = rand(sq=4, sk=7)
    out = sdpa(q, k, v)
    assert out.shape == (2, 3, 4, 8)
    torch.testing.assert_close(out, ref(q, k, v), atol=1e-5, rtol=1e-5)


def test_causal():
    q, k, v = rand()
    torch.testing.assert_close(sdpa(q, k, v, causal=True), ref(q, k, v, causal=True), atol=1e-5, rtol=1e-5)


def test_first_query_causal_sees_only_first_key():
    q, k, v = rand()
    out = sdpa(q, k, v, causal=True)
    torch.testing.assert_close(out[:, :, 0], v[:, :, 0], atol=1e-6, rtol=1e-6)


def test_padding_mask():
    q, k, v = rand(sq=4, sk=6)
    kpm = torch.tensor([[False] * 4 + [True] * 2, [False] * 6])
    torch.testing.assert_close(sdpa(q, k, v, key_padding_mask=kpm), ref(q, k, v, kpm=kpm), atol=1e-5, rtol=1e-5)


def test_padding_keys_have_no_effect():
    q, k, v = rand(sq=3, sk=5)
    kpm = torch.tensor([[False, False, False, True, True]] * 2)
    out1 = sdpa(q, k, v, key_padding_mask=kpm)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 3:] = 100.0
    v2[:, :, 3:] = -100.0
    torch.testing.assert_close(out1, sdpa(q, k2, v2, key_padding_mask=kpm))


def test_causal_and_padding():
    q, k, v = rand(sq=6, sk=6)
    kpm = torch.tensor([[False] * 5 + [True], [False] * 3 + [True] * 3])
    torch.testing.assert_close(sdpa(q, k, v, causal=True, key_padding_mask=kpm),
                               ref(q, k, v, causal=True, kpm=kpm), atol=1e-5, rtol=1e-5)


def test_fully_masked_row_is_zero_not_nan():
    q, k, v = rand(b=1, sq=2, sk=2)
    out = sdpa(q, k, v, key_padding_mask=torch.tensor([[True, True]]))
    assert not torch.isnan(out).any() and torch.all(out == 0)


def test_hand_computed():
    q = torch.tensor([[[[1.0, 0.0]]]])
    k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    v = torch.tensor([[[[10.0, 0.0], [0.0, 10.0]]]])
    w = torch.softmax(torch.tensor([1 / math.sqrt(2), 0.0]), dim=0)
    expected = w[0] * v[0, 0, 0] + w[1] * v[0, 0, 1]
    torch.testing.assert_close(sdpa(q, k, v)[0, 0, 0], expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_dtypes(dtype):
    q, k, v = rand(dtype=dtype)
    out = sdpa(q, k, v, causal=True)
    assert out.dtype == dtype
    torch.testing.assert_close(out.float(), ref(q.float(), k.float(), v.float(), causal=True), atol=2e-3, rtol=2e-3)


def test_gradients_flow():
    q, k, v = (t.requires_grad_() for t in rand())
    sdpa(q, k, v, causal=True).sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None


def test_line_limit():
    n = len((Path(__file__).resolve().parent.parent / "scratch.py").read_text().splitlines())
    assert n <= 50
