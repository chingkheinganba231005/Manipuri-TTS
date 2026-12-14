"""Syllable-level tone and prosody.

Tone in Manipuri lives on the syllable, and its pitch is carried mostly by the
rhyme (nucleus + off-glide + coda). This module:

  * pools token states into syllable states (whole syllable and rhyme-only),
  * contextualizes them with a small transformer over syllables,
  * optionally predicts a discrete pseudo-tone class per syllable (tone head),
  * predicts a P-point log-F0 contour over each rhyme, either by regression or
    by conditional flow matching ("prosody flow": samples a distribution of
    contours instead of averaging them flat),
  * renders syllable contours into a frame-level log-F0 curve that conditions
    the mel decoder.

The rhyme spans come from token durations (MAS during training, the duration
predictor at inference), so training targets and inference inputs use the same
parametrization.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import AdaLN, ConformerBlock, MultiHeadAttention, SinusoidalEmbedding


# ---------------------------------------------------------------------------------
# Token <-> syllable bookkeeping
# ---------------------------------------------------------------------------------

def syllable_assignment(syl_idx: torch.Tensor, n_syl: int) -> torch.Tensor:
    """[B, N] syllable index per token (-1 = none) -> [B, S, N] one-hot float."""
    ar = torch.arange(n_syl, device=syl_idx.device)
    return (syl_idx[:, None, :] == ar[None, :, None]).float()


def syllable_masks(role: torch.Tensor, syl_idx: torch.Tensor, x_mask: torch.Tensor, n_syl: int,
                   rhyme_roles: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token -> syllable assignment, the same restricted to rhyme tokens, and the
    mask of syllables that exist: ([B, S, N], [B, S, N], [B, S])."""
    assign = syllable_assignment(torch.where(x_mask, syl_idx, torch.full_like(syl_idx, -1)), n_syl)
    is_rhyme = torch.zeros_like(x_mask)
    for r in rhyme_roles:
        is_rhyme |= role == r
    assign_rhyme = assign * is_rhyme[:, None, :].float()
    return assign, assign_rhyme, assign.sum(-1) > 0


def pool_tokens(h: torch.Tensor, assign: torch.Tensor) -> torch.Tensor:
    """Mean of token states per syllable. h [B, N, d], assign [B, S, N]."""
    denom = assign.sum(-1, keepdim=True).clamp(min=1.0)
    return torch.bmm(assign, h) / denom


def rhyme_spans(durations: torch.Tensor, assign_rhyme: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame span [start, end) of each syllable's rhyme.

    durations [B, N] (frames per token), assign_rhyme [B, S, N] (rhyme tokens only).
    """
    d = durations.float()
    ends = torch.cumsum(d, dim=1)
    starts = ends - d
    big = 1e9
    has = assign_rhyme > 0
    s = torch.where(has, starts[:, None, :], torch.full_like(assign_rhyme, big)).amin(-1)
    e = torch.where(has, ends[:, None, :], torch.full_like(assign_rhyme, -big)).amax(-1)
    valid = has.any(-1)
    s = torch.where(valid, s, torch.zeros_like(s))
    e = torch.where(valid, e, torch.zeros_like(e))
    return s, e


def contour_positions(starts: torch.Tensor, ends: torch.Tensor, n_points: int) -> torch.Tensor:
    """Frame-centre coordinates of the P sample points of each rhyme: [B, S, P]."""
    q = (torch.arange(n_points, device=starts.device, dtype=torch.float32) + 0.5) / n_points
    return starts[..., None] + (ends - starts)[..., None] * q - 0.5


def sample_contour(lf0: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, n_points: int) -> torch.Tensor:
    """Linear interpolation of a frame curve [B, T] at the contour points -> [B, S, P]."""
    B, T = lf0.shape
    pos = contour_positions(starts, ends, n_points).clamp(0, T - 1)
    lo = pos.floor().long().clamp(0, T - 1)
    hi = (lo + 1).clamp(max=T - 1)
    w = pos - lo.float()
    flat = lf0[:, None, :].expand(B, pos.shape[1], T)
    v_lo = torch.gather(flat, 2, lo)
    v_hi = torch.gather(flat, 2, hi)
    return v_lo * (1 - w) + v_hi * w


def mean_over_spans(x: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """Mean of a frame signal [B, T] inside each span -> [B, S]."""
    T = x.shape[1]
    frames = torch.arange(T, device=x.device, dtype=torch.float32)[None, None, :] + 0.5
    inside = ((frames >= starts[..., None]) & (frames < ends[..., None])).float()
    return (inside * x[:, None, :].float()).sum(-1) / inside.sum(-1).clamp(min=1.0)


def render_contour(points: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,
                   valid: torch.Tensor, T: int) -> torch.Tensor:
    """Piecewise-linear frame curve through all valid contour points -> [B, T].

    Frames before the first point / after the last point hold the nearest value;
    frames between syllables (onsets, pauses) are interpolated.
    """
    B, S, P = points.shape
    pos = contour_positions(starts, ends, P)
    inf = 1e9
    pos = torch.where(valid[..., None], pos, torch.full_like(pos, inf)).reshape(B, S * P)
    val = points.reshape(B, S * P)
    pos, order = torch.sort(pos, dim=1)
    val = torch.gather(val, 1, order)
    n_valid = (pos < inf / 2).sum(1)  # [B]
    frames = torch.arange(T, device=points.device, dtype=pos.dtype)[None].expand(B, T).contiguous()
    right = torch.searchsorted(pos, frames)  # first anchor >= frame
    last = (n_valid - 1).clamp(min=0)[:, None]
    right = torch.minimum(right, last)
    left = torch.clamp(right - 1, min=0)
    p_l, p_r = torch.gather(pos, 1, left), torch.gather(pos, 1, right)
    v_l, v_r = torch.gather(val, 1, left), torch.gather(val, 1, right)
    span = (p_r - p_l).clamp(min=1e-6)
    w = ((frames - p_l) / span).clamp(0, 1)
    out = torch.where(frames >= p_r, v_r, v_l * (1 - w) + v_r * w)
    out = torch.where(frames <= p_l, v_l, out)
    return out * (n_valid > 0)[:, None].to(out.dtype)


# ---------------------------------------------------------------------------------
# Prosody flow (conditional flow matching over syllable contours)
# ---------------------------------------------------------------------------------

class SyllableFlowEstimator(nn.Module):
    def __init__(self, n_points: int, d: int, heads: int, n_layers: int):
        super().__init__()
        self.inp = nn.Linear(n_points, d)
        self.time = nn.Sequential(SinusoidalEmbedding(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.norms = nn.ModuleList([AdaLN(d, d) for _ in range(n_layers)])
        self.attn = nn.ModuleList([MultiHeadAttention(d, heads) for _ in range(n_layers)])
        self.norms2 = nn.ModuleList([AdaLN(d, d) for _ in range(n_layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
                                 for _ in range(n_layers)])
        self.out = nn.Linear(d, n_points)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_t, t, cond, mask):  # x_t [B,S,P], t [B], cond [B,S,d], mask [B,S]
        temb = self.time(t)
        h = self.inp(x_t) + cond
        m = mask[..., None].to(h.dtype)
        for n1, a, n2, ff in zip(self.norms, self.attn, self.norms2, self.ff):
            h = h + a(n1(h, temb), mask)
            h = (h + ff(n2(h, temb))) * m
        return self.out(h) * m


class SyllableProsody(nn.Module):
    def __init__(self, d: int, n_points: int = 4, mode: str = "flow", n_tones: int = 0,
                 context_layers: int = 2, flow_layers: int = 3, heads: int = 4, dropout: float = 0.1,
                 sigma_min: float = 1e-4):
        super().__init__()
        assert mode in ("regression", "flow")
        self.mode, self.P, self.n_tones, self.sigma_min = mode, n_points, n_tones, sigma_min
        self.pool = nn.Linear(2 * d, d)
        self.context = nn.ModuleList([ConformerBlock(d, heads, kernel=5, dropout=dropout)
                                      for _ in range(context_layers)])
        if n_tones > 0:
            self.tone_head = nn.Linear(d, n_tones)
            self.tone_emb = nn.Embedding(n_tones, d)
        if mode == "regression":
            self.reg = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, n_points))
        else:
            self.flow = SyllableFlowEstimator(n_points, d, heads, flow_layers)

    # -- shared encoder ----------------------------------------------------------
    def syllable_states(self, h, g, assign, assign_rhyme, syl_mask):
        s = self.pool(torch.cat([pool_tokens(h, assign), pool_tokens(h, assign_rhyme)], dim=-1))
        s = (s + g[:, None]) * syl_mask[..., None]
        for blk in self.context:
            s = blk(s, syl_mask)
        return s

    def _with_tone(self, s, tone_labels, syl_mask):
        """Add tone embeddings. Returns (conditioning, logits or None)."""
        if self.n_tones == 0:
            return s, None
        logits = self.tone_head(s)
        pred = logits.argmax(-1)
        tone = pred if tone_labels is None else torch.where(tone_labels >= 0, tone_labels, pred)
        return s + self.tone_emb(tone) * syl_mask[..., None], logits

    # -- training ------------------------------------------------------------------
    def forward(self, h, g, assign, assign_rhyme, syl_mask, target, target_valid, tone_labels=None):
        s = self.syllable_states(h, g, assign, assign_rhyme, syl_mask)
        cond, logits = self._with_tone(s, tone_labels, syl_mask)
        losses = {}
        valid = target_valid & syl_mask
        n = valid.sum().clamp(min=1)
        if self.mode == "regression":
            pred = self.reg(cond)
            losses["prosody"] = ((pred - target) ** 2).mean(-1).mul(valid).sum() / n
        else:
            x1 = target
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=x1.device)
            tt = t[:, None, None]
            x_t = (1 - (1 - self.sigma_min) * tt) * x0 + tt * x1
            u = x1 - (1 - self.sigma_min) * x0
            v = self.flow(x_t, t, cond, syl_mask)
            losses["prosody"] = ((v - u) ** 2).mean(-1).mul(valid).sum() / n
        if logits is not None and tone_labels is not None:
            lab = torch.where(syl_mask, tone_labels, torch.full_like(tone_labels, -1))
            if (lab >= 0).any():
                losses["tone"] = F.cross_entropy(logits.transpose(1, 2), lab, ignore_index=-1)
        return losses

    # -- inference ----------------------------------------------------------------
    @torch.no_grad()
    def infer(self, h, g, assign, assign_rhyme, syl_mask, n_steps: int = 10, temperature: float = 1.0,
              tone_override: torch.Tensor | None = None):
        s = self.syllable_states(h, g, assign, assign_rhyme, syl_mask)
        cond, logits = self._with_tone(s, tone_override, syl_mask)
        tones = logits.argmax(-1) if logits is not None else None
        if tone_override is not None and tones is not None:
            tones = torch.where(tone_override >= 0, tone_override, tones)
        if self.mode == "regression":
            return self.reg(cond) * syl_mask[..., None], tones
        B, S, _ = cond.shape
        x = torch.randn(B, S, self.P, device=cond.device) * temperature
        ts = torch.linspace(0, 1, n_steps + 1, device=cond.device)
        for i in range(n_steps):
            t = ts[i].expand(B)
            x = x + (ts[i + 1] - ts[i]) * self.flow(x, t, cond, syl_mask)
        return x * syl_mask[..., None], tones
