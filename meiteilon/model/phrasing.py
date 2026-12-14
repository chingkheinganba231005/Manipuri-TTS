"""Phrasing: how long the gap at each word boundary is.

Written Manipuri puts a space between every pair of words, but speakers group
the words that carry one idea and say them as one quick block: some spaces are
silent joins, others are pauses of different lengths. A duration predictor
trained with a squared error averages these cases into the same short gap
everywhere, which sounds mechanical. Here the gap is modelled explicitly:

* **Boundary tokens**: every space (``<wb>``) and every punctuation break.
* **Break classes from the recordings**: in training, the aligned duration of
  each boundary token is binned by ``break_ms`` (default: under 80 ms = none,
  80 to 300 ms = short pause, 300 ms or more = long pause). No labels are
  needed; they come from the alignment the model learns anyway. Left alone,
  that alignment tends to hand pauses to the neighbouring vowels, so it is
  told where the pauses are: frames of silence lasting ``break_ms[0]`` or
  more are kept on the tokens that can hold a pause (``pause_holders``).
* **Break predictor**: gives the class of every boundary from the text. It is
  trained on those classes and used at inference; any class can be forced. The
  predicted length of each boundary is then kept inside its class's range, so
  the chosen class is what is heard.
* **Spoken phrases**: punctuation and every space with a pause end a phrase.
  Every boundary token gets an embedding of its class, and every token of a
  word an embedding of the word's position in its phrase, counted from the
  start and from the end. These condition the duration predictor, the
  syllable prosody and the decoder, so the quick delivery inside a phrase, the
  lengthening before a break and the pitch reset after it are learned per
  phrase. In training they come from the recording (teacher forcing), at
  inference from the predicted classes.

The text encoder also gets each word's position between punctuation marks,
which tells the break predictor how long the current stretch is.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..frontend.tokenizer import BOS, EOS, R_BREAK, WB

MAX_POS = 8  # word positions 1..8 (the 8th and later share an embedding); 0 = not a word token


def break_names(n_breaks: int) -> tuple[str, ...]:
    if n_breaks == 3:
        return ("none", "short", "long")
    if n_breaks == 2:
        return ("none", "pause")
    return tuple(f"b{i}" for i in range(n_breaks))


def boundary_mask(tok: dict, x_mask: torch.Tensor) -> torch.Tensor:
    """[B, N] True for space (<wb>) and punctuation break tokens."""
    return ((tok["sym"] == WB) | (tok["role"] == R_BREAK)) & x_mask


def pause_holders(tok: dict, x_mask: torch.Tensor) -> torch.Tensor:
    """[B, N] True for the tokens that can hold a pause: boundaries and the sentence edges."""
    return (boundary_mask(tok, x_mask) | (tok["sym"] == BOS) | (tok["sym"] == EOS)) & x_mask


def break_targets(durations: torch.Tensor, bnd: torch.Tensor, frame_ms: float, break_ms) -> torch.Tensor:
    """Break class of every boundary token from its duration in frames; -1 elsewhere."""
    edges = torch.tensor([float(v) for v in break_ms], device=durations.device)
    cls = torch.bucketize(durations.float() * frame_ms, edges, right=True)
    return torch.where(bnd, cls, torch.full_like(cls, -1))


def first_frame(edge_ms: float, frame_ms: float) -> int:
    """Smallest frame count whose length, computed as in break_targets, is at least edge_ms."""
    edge = torch.tensor([float(edge_ms)])
    d = max(0, math.floor(edge_ms / frame_ms) - 1)
    while bool(torch.tensor([float(d)]) * frame_ms < edge):
        d += 1
    return d


def snap_to_breaks(durations: torch.Tensor, breaks: torch.Tensor, frame_ms: float, break_ms) -> torch.Tensor:
    """Keep the frame count of every boundary token inside the range of its
    class (none < 80 ms <= short < 300 ms <= long by default); other tokens as given."""
    firsts = [first_frame(v, frame_ms) for v in break_ms]
    lo = torch.zeros_like(durations)
    hi = torch.full_like(durations, float("inf"))
    for c in range(len(firsts) + 1):
        sel = breaks == c
        if c > 0:
            lo = torch.where(sel, torch.full_like(lo, firsts[c - 1]), lo)
        if c < len(firsts):
            hi = torch.where(sel, torch.full_like(hi, max(1, firsts[c] - 1)), hi)
    return torch.minimum(torch.maximum(durations, lo), hi)


def phrase_boundaries(tok: dict, bnd: torch.Tensor, breaks: torch.Tensor) -> torch.Tensor:
    """Boundaries that end a spoken phrase: punctuation, and spaces with a pause."""
    return bnd & ((tok["role"] == R_BREAK) | (breaks >= 1))


def phrase_positions(word_idx: torch.Tensor, strong: torch.Tensor, x_mask: torch.Tensor,
                     max_pos: int = MAX_POS) -> tuple[torch.Tensor, torch.Tensor]:
    """Position of each token's word inside its phrase, counted from the start
    and from the end (1 = first / last word, clipped at max_pos); 0 for tokens
    that are not part of a word. Phrases are separated by the `strong` tokens."""
    is_word = (word_idx >= 0) & x_mask
    prev = F.pad(word_idx, (1, 0), value=-1)[:, :-1]
    nxt = F.pad(word_idx, (0, 1), value=-1)[:, 1:]
    first = is_word & (word_idx != prev)
    last = is_word & (word_idx != nxt)
    strong = strong & x_mask
    zero = torch.zeros_like(word_idx)
    begun = first.long().cumsum(1)                                     # words begun up to here
    at_prev = torch.where(strong, begun, zero).cummax(1).values        # ... at the last strong boundary
    ending = last.long().flip(1).cumsum(1).flip(1)                     # words ending here or later
    at_next = torch.where(strong, ending, zero).flip(1).cummax(1).values.flip(1)
    from_start = (begun - at_prev - 1).clamp(0, max_pos - 1) + 1
    from_end = (ending - at_next - 1).clamp(0, max_pos - 1) + 1
    return torch.where(is_word, from_start, zero), torch.where(is_word, from_end, zero)


def word_boundary_tokens(sym: np.ndarray, role: np.ndarray, word_idx: np.ndarray) -> list[int]:
    """Index of the boundary token (space or punctuation) right after each word; -1 if none."""
    n_words = int(word_idx.max()) + 1 if len(word_idx) and word_idx.max() >= 0 else 0
    out = []
    for w in range(n_words):
        idx = np.flatnonzero(word_idx == w)
        n = int(idx[-1]) + 1 if len(idx) else len(sym)
        out.append(n if n < len(sym) and (sym[n] == WB or role[n] == R_BREAK) else -1)
    return out


def syllable_phrase_final(sym: np.ndarray, role: np.ndarray, syl_idx: np.ndarray, durations: np.ndarray,
                          n_syllables: int, frame_ms: float, break_ms) -> np.ndarray:
    """Which syllables end a spoken phrase, from aligned token durations: the
    syllable before punctuation or before a space with a pause, and the last one."""
    final = np.zeros(n_syllables, dtype=bool)
    if n_syllables == 0:
        return final
    edges = np.asarray([float(v) for v in break_ms])
    for n in range(1, len(sym)):
        k = syl_idx[n - 1]
        if k < 0:
            continue
        if role[n] == R_BREAK or (sym[n] == WB and np.searchsorted(edges, durations[n] * frame_ms, "right") >= 1):
            final[k] = True
    final[n_syllables - 1] = True
    return final


class BreakPredictor(nn.Module):
    """Break-class logits [B, N, n_breaks] for every token (boundary tokens are the ones used)."""

    def __init__(self, d: int, n_breaks: int, filt: int = 256, kernel: int = 5, dropout: float = 0.1):
        super().__init__()
        self.c1 = nn.Conv1d(d, filt, kernel, padding=kernel // 2)
        self.n1 = nn.LayerNorm(filt)
        self.c2 = nn.Conv1d(filt, filt, kernel, padding=kernel // 2)
        self.n2 = nn.LayerNorm(filt)
        self.out = nn.Linear(filt, n_breaks)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, x_mask, g):
        m = x_mask[:, None, :].to(h.dtype)
        x = ((h + g[:, None]) * x_mask[..., None]).transpose(1, 2)
        x = self.drop(self.n1(torch.relu(self.c1(x * m)).transpose(1, 2))).transpose(1, 2)
        x = self.drop(self.n2(torch.relu(self.c2(x * m)).transpose(1, 2)))
        return self.out(x)

    @staticmethod
    def choose(logits: torch.Tensor, bnd: torch.Tensor, temperature: float = 0.0,
               override: torch.Tensor | None = None) -> torch.Tensor:
        """Classes at boundary tokens (-1 elsewhere): the most likely one, or a
        sample when temperature > 0; `override` >= 0 forces a class."""
        if temperature > 0:
            probs = torch.softmax(logits.float() / temperature, -1)
            pred = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(probs.shape[:-1])
        else:
            pred = logits.argmax(-1)
        if override is not None:
            pred = torch.where(override >= 0, override, pred)
        return torch.where(bnd, pred, torch.full_like(pred, -1))


class PhraseEmbedding(nn.Module):
    """Break-class embeddings on boundary tokens plus word-position-in-phrase
    embeddings on word tokens. Zero at initialization, so a model starts out
    computing what it would without phrasing."""

    def __init__(self, d: int, n_breaks: int, max_pos: int = MAX_POS):
        super().__init__()
        self.max_pos = max_pos
        self.brk = nn.Embedding(n_breaks + 1, d)   # 0: not a boundary
        self.start = nn.Embedding(max_pos + 1, d)  # 0: not a word token
        self.end = nn.Embedding(max_pos + 1, d)
        for emb in (self.brk, self.start, self.end):
            nn.init.zeros_(emb.weight)

    def forward(self, tok: dict, x_mask: torch.Tensor, bnd: torch.Tensor, breaks: torch.Tensor) -> torch.Tensor:
        strong = phrase_boundaries(tok, bnd, breaks)
        ps, pe = phrase_positions(tok["word_idx"], strong, x_mask, self.max_pos)
        b = torch.where(bnd, breaks.clamp(min=0) + 1, torch.zeros_like(breaks))
        return (self.brk(b) + self.start(ps) + self.end(pe)) * x_mask[..., None]
