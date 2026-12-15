"""Conditional flow-matching mel decoder (OT-CFM, as in Matcha-TTS).

The vector-field estimator is a stack of ConvNeXt blocks with interleaved
self-attention, all conditioned through adaptive LayerNorm on the flow time and
the speaker/style vector. Inputs per frame: the noisy mel x_t, the aligned prior
mean mu (mel space), and a conditioning sequence c (aligned text states plus the
rendered log-F0 contour when the prosody module is on).

Two sampling refinements from recent flow-matching TTS:
- Classifier-free guidance (as in Voicebox, F5-TTS and CosyVoice's flow-matching
  decoder): with `cond_drop` > 0, training replaces the text-side conditions
  (mu and c) of that share of utterances by zeros, so the same network also
  learns an unconditional field. Sampling with guidance w follows
  v = v_cond + w * (v_cond - v_uncond), which pushes each frame further towards
  what its text implies. The speaker/style vector is never dropped.
- Sway sampling (F5-TTS): the flow time is warped as t = u + s(cos(pi u / 2) - 1 + u),
  which with s < 0 spends more of the solver's steps early in the flow, where
  the coarse structure of the mel is decided.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .modules import AttentionBlock, ConvNeXtBlock, SinusoidalEmbedding

DEFAULT_TEMPERATURE = 0.667  # noise scale (Matcha-TTS's value); meiteilon.calibrate --tune picks one per model
DEFAULT_GUIDANCE = 0.7       # classifier-free guidance strength (CosyVoice's value)
DEFAULT_SWAY = 0.0           # sway sampling coefficient (F5-TTS uses -1)


def sampling_defaults(cond_drop: float) -> dict:
    """Decoder sampling options for a model trained with this cond_drop: guidance
    only where training taught the unconditional field."""
    return {"temperature": DEFAULT_TEMPERATURE, "guidance": DEFAULT_GUIDANCE if cond_drop > 0 else 0.0,
            "sway": DEFAULT_SWAY}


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
    def __init__(self, estimator: FlowEstimator, sigma_min: float = 1e-4, cond_drop: float = 0.0):
        super().__init__()
        self.estimator = estimator
        self.sigma_min = sigma_min
        self.cond_drop = cond_drop

    def loss(self, x1, mask, mu, c, g):
        """x1: target mel [B, n_mels, T]; mask [B, T]."""
        B = x1.shape[0]
        t = torch.rand(B, device=x1.device, dtype=x1.dtype)
        x0 = torch.randn_like(x1)
        tt = t[:, None, None]
        x_t = (1 - (1 - self.sigma_min) * tt) * x0 + tt * x1
        u = x1 - (1 - self.sigma_min) * x0
        if self.training and self.cond_drop > 0:
            keep = (torch.rand(B, 1, 1, device=x1.device) >= self.cond_drop).to(mu.dtype)
            mu, c = mu * keep, c * keep.to(c.dtype)
        v = self.estimator(x_t, mask, mu, c, t, g)
        m = mask[:, None, :].to(x1.dtype)
        return (((v - u) ** 2) * m).sum() / (m.sum() * x1.shape[1])

    @staticmethod
    def time_grid(n_steps: int, sway: float = 0.0, device=None) -> torch.Tensor:
        """Flow times 0 = t_0 < ... < t_n = 1; sway < 0 packs them towards 0 (sway >= -1 keeps them increasing)."""
        u = torch.linspace(0, 1, n_steps + 1, device=device)
        if sway:
            u = u + sway * (torch.cos(0.5 * math.pi * u) - 1 + u)
        return u

    def velocity(self, x, mask, mu, c, t, g, guidance: float = 0.0):
        if not guidance:
            return self.estimator(x, mask, mu, c, t, g)
        B = x.shape[0]
        v = self.estimator(torch.cat([x, x]), torch.cat([mask, mask]), torch.cat([mu, torch.zeros_like(mu)]),
                           torch.cat([c, torch.zeros_like(c)]), torch.cat([t, t]), torch.cat([g, g]))
        v_cond, v_uncond = v[:B], v[B:]
        return v_cond + guidance * (v_cond - v_uncond)

    @torch.no_grad()
    def sample(self, mask, mu, c, g, n_steps: int = 32, temperature: float = 0.667, solver: str = "euler",
               guidance: float = 0.0, sway: float = 0.0):
        """guidance: classifier-free guidance strength (needs a model trained with cond_drop > 0);
        sway: time-warp coefficient in [-1, 0] (0 = uniform steps)."""
        x = torch.randn_like(mu) * temperature
        ts = self.time_grid(n_steps, sway, mu.device)
        m = mask[:, None, :].to(mu.dtype)
        for i in range(n_steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v = self.velocity(x, mask, mu, c, t0.expand(x.shape[0]), g, guidance)
            if solver == "midpoint":
                x_mid = x + 0.5 * dt * v
                v = self.velocity(x_mid, mask, mu, c, (t0 + 0.5 * dt).expand(x.shape[0]), g, guidance)
            x = (x + dt * v) * m
        return x
