"""Conditional flow-matching mel decoder (OT-CFM, as in Matcha-TTS).

The vector-field estimator is a stack of ConvNeXt blocks with interleaved
self-attention, all conditioned through adaptive LayerNorm on the flow time and
the speaker/style vector. Inputs per frame: the noisy mel x_t, the aligned prior
mean mu (mel space), and a conditioning sequence c (aligned text states plus the
rendered log-F0 contour when the prosody module is on).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .modules import AttentionBlock, ConvNeXtBlock, SinusoidalEmbedding


class FlowEstimator(nn.Module):
    def __init__(self, n_mels: int, cond_dim: int, g_dim: int, d: int = 384, n_blocks: int = 10,
                 heads: int = 6, attn_every: int = 2, kernel: int = 7, dropout: float = 0.0):
        super().__init__()
        self.inp = nn.Linear(2 * n_mels + cond_dim, d)
        self.time = nn.Sequential(SinusoidalEmbedding(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.g_proj = nn.Linear(g_dim, d)
        blocks = []
        for i in range(n_blocks):
            blocks.append(ConvNeXtBlock(d, d, kernel=kernel, dropout=dropout))
            if attn_every and (i + 1) % attn_every == 0:
                blocks.append(AttentionBlock(d, heads, d, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_mels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_t, mask, mu, c, t, g):
        """x_t, mu: [B, n_mels, T]; c: [B, cond_dim, T]; mask: [B, T]; t: [B]; g: [B, g_dim]."""
        h = self.inp(torch.cat([x_t, mu, c], dim=1).transpose(1, 2))
        cond = self.time(t) + self.g_proj(g)
        m = mask[..., None].to(h.dtype)
        h = h * m
        for blk in self.blocks:
            h = blk(h, mask, cond)
        return (self.out(self.out_norm(h)) * m).transpose(1, 2)


class CFMDecoder(nn.Module):
    def __init__(self, estimator: FlowEstimator, sigma_min: float = 1e-4):
        super().__init__()
        self.estimator = estimator
        self.sigma_min = sigma_min

    def loss(self, x1, mask, mu, c, g):
        """x1: target mel [B, n_mels, T]; mask [B, T]."""
        B = x1.shape[0]
        t = torch.rand(B, device=x1.device, dtype=x1.dtype)
        x0 = torch.randn_like(x1)
        tt = t[:, None, None]
        x_t = (1 - (1 - self.sigma_min) * tt) * x0 + tt * x1
        u = x1 - (1 - self.sigma_min) * x0
        v = self.estimator(x_t, mask, mu, c, t, g)
        m = mask[:, None, :].to(x1.dtype)
        return (((v - u) ** 2) * m).sum() / (m.sum() * x1.shape[1])

    @torch.no_grad()
    def sample(self, mask, mu, c, g, n_steps: int = 32, temperature: float = 0.667, solver: str = "euler"):
        x = torch.randn_like(mu) * temperature
        ts = torch.linspace(0, 1, n_steps + 1, device=mu.device)
        m = mask[:, None, :].to(mu.dtype)
        for i in range(n_steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v = self.estimator(x, mask, mu, c, t0.expand(x.shape[0]), g)
            if solver == "midpoint":
                x_mid = x + 0.5 * dt * v
                v = self.estimator(x_mid, mask, mu, c, (t0 + 0.5 * dt).expand(x.shape[0]), g)
            x = (x + dt * v) * m
        return x
