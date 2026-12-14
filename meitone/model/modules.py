"""Shared neural building blocks."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sequence_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """[B] lengths -> [B, T] bool mask (True = valid)."""
    max_len = int(lengths.max()) if max_len is None else max_len
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


# ---------------------------------------------------------------------------------
# Rotary position embedding + attention
# ---------------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, T: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(T, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[None, None], emb.sin()[None, None]  # [1, 1, T, dim]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos.to(x.dtype) + _rotate_half(x) * sin.to(x.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.rope = RotaryEmbedding(self.dk)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        cos, sin = self.rope(T, x.device)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        attn_mask = mask[:, None, None, :]  # keys
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.out(y) * mask[..., None]


# ---------------------------------------------------------------------------------
# Conformer (text side)
# ---------------------------------------------------------------------------------

class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * mult), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(d * mult, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    """Conformer convolution module. LayerNorm instead of BatchNorm, and the
    padding is zeroed before the depthwise convolution so it cannot leak."""

    def __init__(self, d: int, kernel: int = 15, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.norm2 = nn.LayerNorm(d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        m = mask[:, None, :].to(x.dtype)
        y = self.norm(x).transpose(1, 2)
        y = F.glu(self.pw1(y), dim=1) * m
        y = self.dw(y)
        y = F.silu(self.norm2(y.transpose(1, 2))).transpose(1, 2)
        y = self.pw2(y) * m
        return self.drop(y.transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, kernel: int = 15, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ff1 = FeedForward(d, ff_mult, dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads, dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConvModule(d, kernel, dropout)
        self.ff2 = FeedForward(d, ff_mult, dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, mask):
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn_drop(self.attn(self.attn_norm(x), mask))
        x = x + self.conv(x, mask)
        x = x + 0.5 * self.ff2(x)
        return self.norm(x) * mask[..., None]


# ---------------------------------------------------------------------------------
# Conditioning helpers (decoder / flows)
# ---------------------------------------------------------------------------------

class SinusoidalEmbedding(nn.Module):
    """Embedding of a continuous scalar in [0, 1] (flow-matching time)."""

    def __init__(self, dim: int, scale: float = 1000.0):
        super().__init__()
        self.dim, self.scale = dim, scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = self.scale * t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class AdaLN(nn.Module):
    """LayerNorm whose scale and shift come from a conditioning vector."""

    def __init__(self, d: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, 2 * d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):  # x [B, T, d], cond [B, c]
        scale, shift = self.proj(cond)[:, None].chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class ConvNeXtBlock(nn.Module):
    def __init__(self, d: int, cond_dim: int, kernel: int = 7, mult: int = 3, dropout: float = 0.0):
        super().__init__()
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.norm = AdaLN(d, cond_dim)
        self.pw1 = nn.Linear(d, d * mult)
        self.pw2 = nn.Linear(d * mult, d)
        self.gate = nn.Linear(cond_dim, d)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, cond):  # x [B, T, d]
        m = mask[..., None].to(x.dtype)
        y = self.dw((x * m).transpose(1, 2)).transpose(1, 2)
        y = self.pw2(self.drop(F.gelu(self.pw1(self.norm(y, cond)))))
        gate = 1 + self.gate(cond)[:, None]
        return (x + gate * y) * m


class AttentionBlock(nn.Module):
    def __init__(self, d: int, heads: int, cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = AdaLN(d, cond_dim)
        self.attn = MultiHeadAttention(d, heads, dropout)
        self.norm2 = AdaLN(d, cond_dim)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask, cond):
        m = mask[..., None].to(x.dtype)
        x = x + self.attn(self.norm(x, cond), mask)
        x = x + self.ff(self.norm2(x, cond)) * m
        return x * m


# ---------------------------------------------------------------------------------
# Token embedding
# ---------------------------------------------------------------------------------

class FactorizedEmbedding(nn.Module):
    """Sum of embeddings for symbol, role, syllable-position-in-word and tone mark.

    With use_roles=False only the symbol embedding is used (character baseline)."""

    def __init__(self, n_symbols: int, n_roles: int, d: int, n_sylpos: int = 5, use_roles: bool = True):
        super().__init__()
        self.sym = nn.Embedding(n_symbols, d, padding_idx=0)
        self.use_roles = use_roles
        if use_roles:
            self.role = nn.Embedding(n_roles, d, padding_idx=0)
            self.sylpos = nn.Embedding(n_sylpos, d)
            self.tone_mark = nn.Embedding(2, d)
        nn.init.normal_(self.sym.weight, std=d ** -0.5)

    def forward(self, tok: dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.sym(tok["sym"])
        if self.use_roles:
            x = x + self.role(tok["role"]) + self.sylpos(tok["sylpos"]) + self.tone_mark(tok["tone_mark"])
        return x
