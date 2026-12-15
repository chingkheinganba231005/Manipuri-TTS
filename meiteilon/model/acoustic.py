"""MeiteiLon TTS: the full acoustic model.

    tokens (+ word position between punctuation, + frozen MeiteiLon-BERT) ──► Conformer encoder (+ speaker/style) ──► h, mu
                                                │
       break classes at spaces and punctuation: from the alignment (training) / predicted (inference)
                    ──► spoken phrases ──► phrase embeddings added to h (phrasing.py)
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
prosody="none" (B), phrasing=False (B without phrasing), prosody="regression" (C),
n_tones>0 (D), prosody="flow" (E).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from ..frontend import charset as cs
from ..frontend.tokenizer import PARSER_SYMBOLS, R_BREAK, RHYME_ROLES
from .decoder import CFMDecoder, FlowEstimator
from .mas import generate_path, maximum_path
from .modules import ConformerBlock, FactorizedEmbedding, sequence_mask
from .phrasing import (MAX_POS, BreakPredictor, PhraseEmbedding, boundary_mask, break_names, break_targets,
                       first_frame, pause_holders, phrase_positions, snap_to_breaks)
from .prosody import SyllableProsody, mean_over_spans, render_contour, rhyme_spans, sample_contour, syllable_masks
from .text_bert import FrozenBERTFeatures


class TextEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, n_symbols: int, n_roles: int):
        super().__init__()
        d = cfg.d_model
        self.emb = FactorizedEmbedding(n_symbols, n_roles, d, use_roles=cfg.use_roles)
        self.punct_start = self.punct_end = None
        if cfg.phrasing:  # word position between punctuation marks, from the start and from the end
            self.punct_start = nn.Embedding(MAX_POS + 1, d)
            self.punct_end = nn.Embedding(MAX_POS + 1, d)
            for emb in (self.punct_start, self.punct_end):
                nn.init.normal_(emb.weight, std=d ** -0.5)
        self.bert = None
        if cfg.text_bert_arch:  # frozen MeiteiLon-BERT, added through a zero-initialized projection
            if cfg.tokenizer != "parser":
                raise ValueError("text_bert reads parser tokens; use tokenizer=parser")
            self.bert = FrozenBERTFeatures(cfg.text_bert_arch, d, cfg.text_bert)
        self.blocks = nn.ModuleList([ConformerBlock(d, cfg.enc_heads, cfg.enc_kernel, dropout=cfg.dropout)
                                     for _ in range(cfg.enc_layers)])
        self.proj_mu = nn.Linear(d, cfg.n_mels)

    def forward(self, tok, x_mask, g):
        x = self.emb(tok)
        if self.bert is not None:
            x = x + self.bert(tok, x_mask)
        if self.punct_start is not None:
            ps, pe = phrase_positions(tok["word_idx"], tok["role"] == R_BREAK, x_mask)
            x = x + self.punct_start(ps) + self.punct_end(pe)
        h = (x + g[:, None]) * x_mask[..., None]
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


def syllable_duration_loss(logw: torch.Tensor, durations: torch.Tensor, syl_idx: torch.Tensor,
                           x_mask: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Squared log error of every syllable's total duration, predicted against aligned.

    The token loss scores the onset and the vowel separately. Where the alignment
    splits a syllable between them inconsistently (a tapped R and a short vowel),
    the typical length of each part adds up to too short a syllable; matching the
    sum fixes the total and leaves the split to the token loss. Tokens outside
    syllables (breaks, specials: syl_idx -1) are left out."""
    valid = x_mask & (syl_idx >= 0)
    if not bool(valid.any()):
        return logw.sum() * 0.0
    S = int(syl_idx.max()) + 1
    idx = torch.where(valid, syl_idx, torch.full_like(syl_idx, S))
    zeros = torch.zeros(logw.shape[0], S + 1, device=logw.device, dtype=torch.float32)
    pred = zeros.scatter_add(1, idx, torch.exp(logw.float()) * valid)
    tgt = zeros.scatter_add(1, idx, durations.float() * valid)
    n = zeros.scatter_add(1, idx, valid.float())
    ok = (n[:, :S] > 0) & (tgt[:, :S] > 0)
    err = torch.log(pred[:, :S] + eps) - torch.log(tgt[:, :S] + eps)
    return (err ** 2)[ok].mean()


# Voicing classes of the parser symbols, for the voicing guide of the alignment.
VOICELESS_OBSTRUENTS = ("K", "KH", "P", "PH", "T", "TH", "CH", "S")
_VOICING_CLASS = torch.tensor([1 if s in VOICELESS_OBSTRUENTS else 2 if s in cs.VOWEL_SYMBOLS else 0
                               for s in PARSER_SYMBOLS])


def voicing_classes(sym: torch.Tensor) -> torch.Tensor:
    """[B, N] parser symbol ids -> 1 for voiceless obstruents, 2 for vowels, 0 otherwise."""
    lut = _VOICING_CLASS.to(sym.device)
    return lut[sym.clamp(0, len(lut) - 1)]


class MeiteiLonModel(nn.Module):
    def __init__(self, cfg: ModelConfig, n_symbols: int, n_roles: int, n_speakers: int, n_styles: int,
                 frame_ms: float = 1000.0 * 256 / 24000):
        super().__init__()
        self.cfg = cfg
        self.frame_ms = frame_ms
        d = cfg.d_model
        self.spk = nn.Embedding(n_speakers, d)
        self.style = nn.Embedding(n_styles, d)
        self.quality = None
        if cfg.quality_bins > 0:
            # Recording-quality class of the utterance (0 = unknown), for the mel decoder only:
            # it changes how the speech sounds, never what is said or its timing. Starts at zero.
            self.quality = nn.Embedding(cfg.quality_bins + 1, d)
            nn.init.zeros_(self.quality.weight)
        self.encoder = TextEncoder(cfg, n_symbols, n_roles)
        self.duration = DurationPredictor(d, cfg.dur_filter, cfg.dur_kernel, cfg.dropout)
        self.breaks = self.phrase = None
        if cfg.phrasing:
            firsts = [first_frame(float(v), frame_ms) for v in cfg.break_ms]
            if not firsts or firsts[0] < 2 or any(b <= a for a, b in zip(firsts, firsts[1:])):
                raise ValueError(f"model.break_ms must be increasing milliseconds, each class at least one frame "
                                 f"({frame_ms:.1f} ms) wide; got {cfg.break_ms}")
            n_breaks = len(firsts) + 1
            self.breaks = BreakPredictor(d, n_breaks, cfg.dur_filter, 5, cfg.dropout)
            self.phrase = PhraseEmbedding(d, n_breaks)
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
        self.decoder = CFMDecoder(est, cfg.sigma_min, cfg.cfm_cond_drop)

    @property
    def min_pause_frames(self) -> int:
        """Frames of silence that make a pause (`break_ms[0]`), for the dataset's pause mask."""
        return first_frame(float(self.cfg.break_ms[0]), self.frame_ms)

    # ---------------------------------------------------------------------------
    def global_cond(self, spk, style):
        return self.spk(spk) + self.style(style)

    def decoder_cond(self, g, quality: torch.Tensor | None):
        """The decoder's global condition: speaker and style plus the quality class (if the model has one)."""
        if self.quality is None:
            return g
        if quality is None:
            quality = torch.zeros(g.shape[0], dtype=torch.long, device=g.device)
        quality = quality.to(g.device).long()
        if self.training and self.cfg.quality_drop > 0:
            keep = torch.rand(quality.shape, device=quality.device) >= self.cfg.quality_drop
            quality = quality * keep
        return g + self.quality(quality)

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

    def _mas(self, mu_x, y, x_mask, y_mask, backend, tok=None, pause=None, vuv=None):
        """Monotonic alignment search on the prior (float32 for stability) -> [B, N, T].

        `pause` [B, T] marks the frames inside pauses (dataset `pause_frames`).
        Each of them costs `pause_penalty` nats per mel bin on a token that
        cannot hold a pause, so pauses land on spaces, punctuation and the
        sentence edges instead of the neighbouring vowels.

        `vuv` [B, T] marks the voiced frames (parser tokens only). A voiced
        frame costs `voicing_penalty` on a voiceless obstruent (K, P, T, S and
        their aspirates) and an unvoiced frame costs `vowel_voicing_penalty` on a
        vowel, so the onset/vowel boundary sits where voicing starts instead of
        drifting into the vowel.
        """
        mu32, y32 = mu_x.float(), y.float()
        logp = (-0.5 * (y32 ** 2).sum(1)[:, None, :]
                + torch.bmm(mu32, y32)
                - 0.5 * (mu32 ** 2).sum(-1)[..., None])  # [B, N, T]
        if pause is not None and tok is not None and self.cfg.pause_penalty > 0:
            off = ~pause_holders(tok, x_mask)
            logp = logp - (self.cfg.pause_penalty * self.cfg.n_mels) * (off[:, :, None] & pause[:, None, :]).float()
        cfg = self.cfg
        if (vuv is not None and tok is not None and cfg.tokenizer == "parser"
                and (cfg.voicing_penalty > 0 or cfg.vowel_voicing_penalty > 0)):
            vc = voicing_classes(tok["sym"]) * x_mask
            v = vuv.bool()[:, None, :]
            cost = (cfg.voicing_penalty * ((vc == 1)[:, :, None] & v).float()
                    + cfg.vowel_voicing_penalty * ((vc == 2)[:, :, None] & ~v).float())
            logp = logp - cfg.n_mels * cost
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
            attn = self._mas(mu_x, y, x_mask, y_mask, mas_backend, tok, batch.get("pause"), batch.get("vuv"))
        durations = attn.sum(-1)  # [B, N]

        losses: dict[str, torch.Tensor] = {}
        e = 0.0
        if self.breaks is not None:
            # Break classes of the recording (from the alignment) teach the break
            # predictor and, teacher-forced, give the phrase embeddings.
            bnd = boundary_mask(tok, x_mask)
            brk = break_targets(durations, bnd, self.frame_ms, cfg.break_ms)
            logits = self.breaks(h.detach(), x_mask, g.detach())
            if bnd.any():
                losses["break"] = F.cross_entropy(logits[bnd].float(), brk[bnd])
                names = break_names(logits.shape[-1])
                for i in range(1, len(names)):
                    losses[f"stat_break_{names[i]}"] = (brk[bnd] == i).float().mean()
            else:
                losses["break"] = logits.sum() * 0.0
            e = self.phrase(tok, x_mask, bnd, brk)

        logw_target = torch.log(durations + 1e-8) * x_mask
        logw = self.duration(h.detach() + e, x_mask, g.detach())
        losses["dur"] = ((logw - logw_target) ** 2).sum() / x_mask.sum()
        if cfg.w_dur_syl > 0:
            losses["dur_syl"] = syllable_duration_loss(logw, durations, tok["syl_idx"], x_mask)
        hp = h + e                                          # phrase-aware token states

        attn_t = attn.transpose(1, 2).to(h.dtype)          # [B, T, N]
        mu_y = torch.bmm(attn_t, mu_x).transpose(1, 2)      # [B, n_mels, T]
        h_y = torch.bmm(attn_t, hp.to(h.dtype))             # [B, T, d]
        ym = y_mask[:, None, :].to(y.dtype)
        losses["prior"] = (0.5 * ((y - mu_y.float()) ** 2 + math.log(2 * math.pi)) * ym).sum() / (ym.sum() * cfg.n_mels)

        f0_frames = None
        if self.prosody is not None:
            pt = self._prosody_targets(batch, durations, x_mask)
            tone = batch.get("tone")
            if tone is not None:
                tone = tone[:, :pt["S"]]
            pl = self.prosody(hp, g, pt["assign"], pt["assign_rhyme"], pt["syl_mask"], pt["target"], pt["valid"], tone)
            losses.update(pl)
            # Teacher forcing: the decoder sees the same contour parametrization
            # it will receive from the prosody module at inference time.
            f0_frames = render_contour(pt["target"], pt["starts"], pt["ends"], pt["valid"], y.shape[2])

        c = self._frame_condition(h_y, f0_frames)
        losses["cfm"] = self.decoder.loss(y, y_mask, mu_y, c, self.decoder_cond(g, batch.get("quality")))

        total = (cfg.w_dur * losses["dur"] + cfg.w_dur_syl * losses.get("dur_syl", 0.0)
                 + cfg.w_prior * losses["prior"] + cfg.w_cfm * losses["cfm"]
                 + cfg.w_prosody * losses.get("prosody", 0.0) + cfg.w_tone * losses.get("tone", 0.0)
                 + cfg.w_break * losses.get("break", 0.0))
        losses["total"] = total
        losses["_durations"] = durations.detach()
        return losses

    # ---------------------------------------------------------------------------
    @torch.no_grad()
    def synthesize(self, tok: dict, x_lengths: torch.Tensor, speaker: torch.Tensor, style: torch.Tensor,
                   n_syllables: torch.Tensor | None = None, length_scale: float = 1.0, n_steps: int = 32,
                   temperature: float = 0.667, prosody_temperature: float = 0.8, prosody_steps: int = 10,
                   tone_override: torch.Tensor | None = None, durations: torch.Tensor | None = None,
                   contour_override: torch.Tensor | None = None, solver: str = "euler",
                   break_override: torch.Tensor | None = None, break_temperature: float = 0.0,
                   guidance: float = 0.0, sway: float = 0.0, dur_scale: float = 1.0,
                   break_bias: torch.Tensor | None = None, quality: int | torch.Tensor | None = None) -> dict:
        """Returns normalized mel [B, n_mels, T] plus intermediate predictions.

        With `durations` (teacher-forced timing) the break classes are read from
        those durations; otherwise they are predicted (`break_override` [B, N]:
        a class >= 0 at a boundary token forces it) and the predicted length of
        every boundary token is kept inside its class's range.

        Calibration (meiteilon.calibrate): `dur_scale` multiplies the predicted
        length of every token that cannot hold a pause; `break_bias` [2, classes]
        is added to the break logits of spaces (row 0) and punctuation (row 1).
        `quality`: the recording-quality class asked of the decoder (models trained
        with model.quality_bins; 0 or None = unknown)."""
        x_mask = sequence_mask(x_lengths, tok["sym"].shape[1])
        g = self.global_cond(speaker, style)
        h, mu_x = self.encoder(tok, x_mask, g)
        breaks, e = None, 0.0
        if self.breaks is not None:
            bnd = boundary_mask(tok, x_mask)
            if durations is not None:
                breaks = break_targets(durations, bnd, self.frame_ms, self.cfg.break_ms)
            else:
                logits = self.breaks(h, x_mask, g)
                if break_bias is not None:
                    punct = (tok["role"] == R_BREAK)[..., None]
                    bias = break_bias.to(device=logits.device, dtype=logits.dtype)
                    logits = logits + torch.where(punct, bias[1], bias[0])
                breaks = BreakPredictor.choose(logits, bnd, break_temperature, break_override)
            e = self.phrase(tok, x_mask, bnd, breaks)
        hp = (h + e).to(h.dtype)
        if durations is None:
            logw = self.duration(hp, x_mask, g)
            w = torch.exp(logw) * length_scale
            if dur_scale != 1.0:
                w = w * torch.where(pause_holders(tok, x_mask), 1.0, dur_scale)
            durations = torch.ceil(w) * x_mask
            if breaks is not None:  # each gap's length stays inside its class's range
                durations = snap_to_breaks(durations, breaks, self.frame_ms, self.cfg.break_ms)
            durations = durations.clamp(min=1) * x_mask
        y_lengths = durations.sum(1).long().clamp(min=1)
        T = int(y_lengths.max())
        y_mask = sequence_mask(y_lengths, T)
        attn = generate_path(durations.long(), (x_mask[:, :, None] & y_mask[:, None, :]).float())
        attn_t = attn.transpose(1, 2).to(h.dtype)
        mu_y = torch.bmm(attn_t, mu_x).transpose(1, 2)
        h_y = torch.bmm(attn_t, hp)

        out = {"durations": durations, "y_lengths": y_lengths, "breaks": breaks}
        f0_frames = None
        if self.prosody is not None:
            S = max(int(n_syllables.max()) if n_syllables is not None else int(tok["syl_idx"].max()) + 1, 1)
            assign, assign_rhyme, syl_mask = self._syllable_inputs(tok, x_mask, S)
            starts, ends = rhyme_spans(durations, assign_rhyme)
            contours, tones = self.prosody.infer(hp, g, assign, assign_rhyme, syl_mask, prosody_steps,
                                                 prosody_temperature, tone_override)
            if contour_override is not None:
                contours = torch.where(torch.isnan(contour_override), contours, contour_override)
            f0_frames = render_contour(contours, starts, ends, syl_mask, T)
            out.update({"contours": contours, "tones": tones, "lf0_frames": f0_frames,
                        "rhyme_starts": starts, "rhyme_ends": ends})
        c = self._frame_condition(h_y, f0_frames)
        if isinstance(quality, int):
            quality = torch.full((g.shape[0],), quality, dtype=torch.long, device=g.device)
        out["mel"] = self.decoder.sample(y_mask, mu_y, c, self.decoder_cond(g, quality), n_steps, temperature,
                                         solver, guidance, sway)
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
        return self._mas(mu_x, y, x_mask, y_mask, mas_backend, tok, batch.get("pause"), batch.get("vuv")).sum(-1)

    @torch.no_grad()
    def reference_prosody(self, batch: dict, mas_backend: str = "auto") -> dict:
        """Ground-truth durations (MAS) and rhyme contours of recorded utterances.

        Returns {"durations": [B, N]} and, with the prosody module, "contours"
        [B, S, P] with NaN where a rhyme has too little voicing (synthesize()
        fills those from the model), "valid", "starts", "ends", "voiced".
        """
        durations = self.align(batch, mas_backend)
        out = {"durations": durations}
        x_mask = sequence_mask(batch["x_lengths"], batch["tokens"]["sym"].shape[1])
        out["breaks"] = break_targets(durations, boundary_mask(batch["tokens"], x_mask), self.frame_ms,
                                      self.cfg.break_ms)
        if self.prosody is not None:
            pt = self._prosody_targets(batch, durations, x_mask)
            nan = torch.full_like(pt["target"], float("nan"))
            out.update({"contours": torch.where(pt["valid"][..., None], pt["target"], nan), "valid": pt["valid"],
                        "starts": pt["starts"], "ends": pt["ends"], "voiced": pt["voiced"]})
        return out
