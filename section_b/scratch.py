"""Masked scaled dot-product attention written from scratch in plain PyTorch."""
import math

import torch


def sdpa(q, k, v, causal=False, key_padding_mask=None):
    """q: (batch, heads, seq_q, head_dim); k, v: (batch, heads, seq_k, head_dim).

    key_padding_mask: bool (batch, seq_k), True marks a padding key to ignore.
    causal=True lets query i see keys 0..i only (seq_q == seq_k assumed).
    Returns (batch, heads, seq_q, head_dim). A query row with no visible key returns zeros.
    """
    d = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)  # (b, h, sq, sk)
    sq, sk = scores.shape[-2], scores.shape[-1]
    blocked = torch.zeros(sq, sk, dtype=torch.bool, device=q.device)
    if causal:
        blocked = torch.triu(torch.ones(sq, sk, dtype=torch.bool, device=q.device), diagonal=1)
    blocked = blocked.view(1, 1, sq, sk)
    if key_padding_mask is not None:
        blocked = blocked | key_padding_mask.to(torch.bool).view(-1, 1, 1, sk)
    scores = scores.float().masked_fill(blocked, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    weights = torch.nan_to_num(weights, nan=0.0)  # rows where every key is blocked
    return torch.matmul(weights.to(v.dtype), v)
