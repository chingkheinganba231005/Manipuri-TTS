"""MeiteiLon TTS: the full acoustic model.

    tokens ──► factorized embedding ──► Conformer encoder (+ speaker/style) ──► h, mu
                                                │
                    MAS (training) / duration predictor (inference) ──► token durations
                                                │
          syllable pooling ──► syllable context ──► [tone head] ──► prosody (flow | regression)
                                                │                         │
                       expand h, mu to frames ◄─┘          rendered rhyme log-F0 contour
                                                │                         │
                                   CFM mel decoder (OT flow matching) ◄───┘
                                                │
                                       BigVGAN-v2 vocoder (separate)

Ablation switches (ModelConfig): tokenizer="char" + use_roles=False (A),
prosody="none" (B), prosody="regression" (C), n_tones>0 (D), prosody="flow" (E).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..frontend.tokenizer import RHYME_ROLES
from .decoder import CFMDecoder, FlowEstimator
from .mas import generate_path, maximum_path
from .modules import ConformerBlock, FactorizedEmbedding, sequence_mask
from .prosody import SyllableProsody, mean_over_spans, render_contour, rhyme_spans, sample_contour, syllable_masks


class TextEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, n_symbols: int, n_roles: int):
        super().__init__()
        d = cfg.d_model
        self.emb = FactorizedEmbedding(n_symbols, n_roles, d, use_roles=cfg.use_roles)
        self.blocks = nn.ModuleList([ConformerBlock(d, cfg.enc_heads, cfg.enc_kernel, dropout=cfg.dropout)
                                     for _ in range(cfg.enc_layers)])
        self.proj_mu = nn.Linear(d, cfg.n_mels)

    def forward(self, tok, x_mask, g):
        h = (self.emb(tok) + g[:, None]) * x_mask[..., None]
        for blk in self.blocks:
            h = blk(h, x_mask)
        return h, self.proj_mu(h)


class DurationPredictor(nn.Module):
    def __init__(self, d: int, filt: int, kernel: int, dropout: float):
        super().__init__()
        self.c1 = nn.Conv1d(d, filt, kernel, padding=kernel // 2)
        self.n1 = nn.LayerNorm(filt)
        self.c2 = nn.Conv1d(filt, filt, kernel, padding=kernel // 2)
        self.n2 = nn.LayerNorm(filt)
        self.out = nn.Linear(filt, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, x_mask, g):  # -> log durations [B, N]
        m = x_mask[:, None, :].to(h.dtype)
        x = ((h + g[:, None]) * x_mask[..., None]).transpose(1, 2)
        x = self.drop(self.n1(torch.relu(self.c1(x * m)).transpose(1, 2))).transpose(1, 2)
        x = self.drop(self.n2(torch.relu(self.c2(x * m)).transpose(1, 2)))
        return self.out(x).squeeze(-1) * x_mask


class MeiteiLonModel(nn.Module):
    def __init__(self, cfg: ModelConfig, n_symbols: int, n_roles: int, n_speakers: int, n_styles: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.spk = nn.Embedding(n_speakers, d)
        self.style = nn.Embedding(n_styles, d)
        self.encoder = TextEncoder(cfg, n_symbols, n_roles)
        self.duration = DurationPredictor(d, cfg.dur_filter, cfg.dur_kernel, cfg.dropout)
        self.prosody = None
        if cfg.prosody != "none":
            if cfg.tokenizer != "parser":
                raise ValueError("the prosody module needs syllables: use tokenizer='parser'")
            self.prosody = SyllableProsody(d, cfg.n_points, cfg.prosody, cfg.n_tones,
                                           cfg.prosody_context_layers, cfg.prosody_flow_layers,
                                           heads=cfg.enc_heads, dropout=cfg.dropout, sigma_min=cfg.sigma_min)
            self.pitch_emb = nn.Sequential(nn.Conv1d(1, cfg.cond_dim, 5, padding=2), nn.SiLU(),
                                           nn.Conv1d(cfg.cond_dim, cfg.cond_dim, 5, padding=2))
            # Zero-init: a model warm-started from a no-prosody checkpoint (B)
            # starts out computing exactly what B computed.
            nn.init.zeros_(self.pitch_emb[-1].weight)
            nn.init.zeros_(self.pitch_emb[-1].bias)
        self.cond_proj = nn.Linear(d, cfg.cond_dim)
        est = FlowEstimator(cfg.n_mels, cfg.cond_dim, d, cfg.dec_dim, cfg.dec_blocks, cfg.dec_heads,
                            cfg.dec_attn_every, cfg.dec_kernel)
        self.decoder = CFMDecoder(est, cfg.sigma_min)

    # ---------------------------------------------------------------------------
    def global_cond(self, spk, style):
        return self.spk(spk) + self.style(style)

    def _syllable_inputs(self, tok, x_mask, n_syl_max):
        return syllable_masks(tok["role"], tok["syl_idx"], x_mask, n_syl_max, RHYME_ROLES)

    def _prosody_targets(self, batch, durations, x_mask):
        """Ground-truth rhyme contours under the given token durations."""
        S = max(int(batch["n_syllables"].max()), 1)
        assign, assign_rhyme, syl_mask = self._syllable_inputs(batch["tokens"], x_mask, S)
        starts, ends = rhyme_spans(durations, assign_rhyme)
        target = sample_contour(batch["lf0"], starts, ends, self.cfg.n_points)
        voiced = mean_over_spans(batch["vuv"].float(), starts, ends)
        valid = syl_mask & (voiced >= self.cfg.min_voiced_ratio) & (ends - starts >= 2)
        return {"assign": assign, "assign_rhyme": assign_rhyme, "syl_mask": syl_mask, "starts": starts,
                "ends": ends, "target": target, "valid": valid, "voiced": voiced, "S": S}

    def _mas(self, mu_x, y, x_mask, y_mask, backend):
        """Monotonic alignment search on the prior (float32 for stability) -> [B, N, T]."""
        mu32, y32 = mu_x.float(), y.float()
        logp = (-0.5 * (y32 ** 2).sum(1)[:, None, :]
                + torch.bmm(mu32, y32)
                - 0.5 * (mu32 ** 2).sum(-1)[..., None])  # [B, N, T]
        attn_mask = (x_mask[:, :, None] & y_mask[:, None, :]).float()
        return maximum_path(logp, attn_mask, backend=backend).float()

    def _frame_condition(self, h_y, f0_frames):
        c = self.cond_proj(h_y).transpose(1, 2)  # [B, cond, T]
        if self.prosody is not None:
            c = c + self.pitch_emb(f0_frames[:, None, :])
        return c

    # ---------------------------------------------------------------------------
    def forward(self, batch: dict, mas_backend: str = "auto") -> dict[str, torch.Tensor]:
        cfg = self.cfg
        tok = batch["tokens"]
        x_mask = sequence_mask(batch["x_lengths"], tok["sym"].shape[1])
        y = batch["mel"]  # normalized [B, n_mels, T]
        y_mask = sequence_mask(batch["y_lengths"], y.shape[2])
        g = self.global_cond(batch["speaker"], batch["style"])
        h, mu_x = self.encoder(tok, x_mask, g)

        with torch.no_grad():
            attn = self._mas(mu_x, y, x_mask, y_mask, mas_backend)
        durations = attn.sum(-1)  # [B, N]

        losses: dict[str, torch.Tensor] = {}
        logw_target = torch.log(durations + 1e-8) * x_mask
        logw = self.duration(h.detach(), x_mask, g.detach())
        losses["dur"] = ((logw - logw_target) ** 2).sum() / x_mask.sum()

        attn_t = attn.transpose(1, 2).to(h.dtype)          # [B, T, N]
        mu_y = torch.bmm(attn_t, mu_x).transpose(1, 2)      # [B, n_mels, T]
        h_y = torch.bmm(attn_t, h)                          # [B, T, d]
        ym = y_mask[:, None, :].to(y.dtype)
        losses["prior"] = (0.5 * ((y - mu_y.float()) ** 2 + math.log(2 * math.pi)) * ym).sum() / (ym.sum() * cfg.n_mels)

        f0_frames = None
        if self.prosody is not None:
            pt = self._prosody_targets(batch, durations, x_mask)
            tone = batch.get("tone")
            if tone is not None:
                tone = tone[:, :pt["S"]]
            pl = self.prosody(h, g, pt["assign"], pt["assign_rhyme"], pt["syl_mask"], pt["target"], pt["valid"], tone)
            losses.update(pl)
            # Teacher forcing: the decoder sees the same contour parametrization
            # it will receive from the prosody module at inference time.
            f0_frames = render_contour(pt["target"], pt["starts"], pt["ends"], pt["valid"], y.shape[2])

        c = self._frame_condition(h_y, f0_frames)
        losses["cfm"] = self.decoder.loss(y, y_mask, mu_y, c, g)

        total = (cfg.w_dur * losses["dur"] + cfg.w_prior * losses["prior"] + cfg.w_cfm * losses["cfm"]
                 + cfg.w_prosody * losses.get("prosody", 0.0) + cfg.w_tone * losses.get("tone", 0.0))
        losses["total"] = total
        losses["_durations"] = durations.detach()
        return losses

    # ---------------------------------------------------------------------------
    @torch.no_grad()
    def synthesize(self, tok: dict, x_lengths: torch.Tensor, speaker: torch.Tensor, style: torch.Tensor,
                   n_syllables: torch.Tensor | None = None, length_scale: float = 1.0, n_steps: int = 32,
                   temperature: float = 0.667, prosody_temperature: float = 0.8, prosody_steps: int = 10,
                   tone_override: torch.Tensor | None = None, durations: torch.Tensor | None = None,
                   contour_override: torch.Tensor | None = None, solver: str = "euler") -> dict:
        """Returns normalized mel [B, n_mels, T] plus intermediate predictions."""
        x_mask = sequence_mask(x_lengths, tok["sym"].shape[1])
        g = self.global_cond(speaker, style)
        h, mu_x = self.encoder(tok, x_mask, g)
        if durations is None:
            logw = self.duration(h, x_mask, g)
            durations = torch.ceil(torch.exp(logw) * length_scale) * x_mask
            durations = durations.clamp(min=1) * x_mask
        y_lengths = durations.sum(1).long().clamp(min=1)
        T = int(y_lengths.max())
        y_mask = sequence_mask(y_lengths, T)
        attn = generate_path(durations.long(), (x_mask[:, :, None] & y_mask[:, None, :]).float())
        attn_t = attn.transpose(1, 2).to(h.dtype)
        mu_y = torch.bmm(attn_t, mu_x).transpose(1, 2)
        h_y = torch.bmm(attn_t, h)

        out = {"durations": durations, "y_lengths": y_lengths}
        f0_frames = None
        if self.prosody is not None:
            S = max(int(n_syllables.max()) if n_syllables is not None else int(tok["syl_idx"].max()) + 1, 1)
            assign, assign_rhyme, syl_mask = self._syllable_inputs(tok, x_mask, S)
            starts, ends = rhyme_spans(durations, assign_rhyme)
            contours, tones = self.prosody.infer(h, g, assign, assign_rhyme, syl_mask, prosody_steps,
                                                 prosody_temperature, tone_override)
            if contour_override is not None:
                contours = torch.where(torch.isnan(contour_override), contours, contour_override)
            f0_frames = render_contour(contours, starts, ends, syl_mask, T)
            out.update({"contours": contours, "tones": tones, "lf0_frames": f0_frames,
                        "rhyme_starts": starts, "rhyme_ends": ends})
        c = self._frame_condition(h_y, f0_frames)
        out["mel"] = self.decoder.sample(y_mask, mu_y, c, g, n_steps, temperature, solver)
        out["mu"] = mu_y
        return out

    @torch.no_grad()
    def align(self, batch: dict, mas_backend: str = "auto") -> torch.Tensor:
        """MAS token durations [B, N] for ground-truth audio."""
        tok = batch["tokens"]
        x_mask = sequence_mask(batch["x_lengths"], tok["sym"].shape[1])
        y = batch["mel"]
        y_mask = sequence_mask(batch["y_lengths"], y.shape[2])
        g = self.global_cond(batch["speaker"], batch["style"])
        _, mu_x = self.encoder(tok, x_mask, g)
        return self._mas(mu_x, y, x_mask, y_mask, mas_backend).sum(-1)

    @torch.no_grad()
    def reference_prosody(self, batch: dict, mas_backend: str = "auto") -> dict:
        """Ground-truth durations (MAS) and rhyme contours of recorded utterances.

        Returns {"durations": [B, N]} and, with the prosody module, "contours"
        [B, S, P] with NaN where a rhyme has too little voicing (synthesize()
        fills those from the model), "valid", "starts", "ends", "voiced".
        """
        durations = self.align(batch, mas_backend)
        out = {"durations": durations}
        if self.prosody is not None:
            x_mask = sequence_mask(batch["x_lengths"], batch["tokens"]["sym"].shape[1])
            pt = self._prosody_targets(batch, durations, x_mask)
            nan = torch.full_like(pt["target"], float("nan"))
            out.update({"contours": torch.where(pt["valid"][..., None], pt["target"], nan), "valid": pt["valid"],
                        "starts": pt["starts"], "ends": pt["ends"], "voiced": pt["voiced"]})
        return out
