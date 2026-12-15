"""MeiteiLon-BERT: a masked language model over the parser's tokens (PL-BERT style).

PL-BERT (Li et al., ICASSP 2023) showed that a phoneme-level BERT, trained on
text alone to recover masked phonemes and to name the word each phoneme belongs
to, improves the prosody of a TTS model that uses it as its text encoder, most
of all on sentences unlike the training transcripts. Phoneme-tone BERTs do the
same for Thai. Meitei Mayek needs no G2P step: the syllable parser already
gives one token per sound, so the BERT reads exactly the TTS model's tokens and
its features line up with them one to one.

Pretraining (`meiteilon.text_pretrain`), on Wikipedia and transcripts:
  * whole syllables are masked (all their tokens at once) and their symbols
    predicted;
  * every token predicts its word, from a vocabulary of frequent words: a
    representation that knows which word it is in is what lexical tone and
    phrasing need.

In the TTS model the BERT is frozen; its last layer goes through a
zero-initialized projection into the text encoder's input, so a model with it
starts out computing exactly what it would compute without it.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .modules import ConformerBlock, FactorizedEmbedding

# No dropout: the text corpus is large next to the model, and dropout costs a
# third of a CPU step. In the TTS model the BERT is frozen and runs in eval mode.
DEFAULT_ARCH = {"d": 192, "layers": 4, "heads": 4, "kernel": 7, "dropout": 0.0}


class SyllableBERT(nn.Module):
    def __init__(self, n_symbols: int, n_roles: int, n_words: int, d: int = 192, layers: int = 4, heads: int = 4,
                 kernel: int = 7, dropout: float = 0.1):
        super().__init__()
        self._arch = {"n_symbols": n_symbols, "n_roles": n_roles, "n_words": n_words, "d": d, "layers": layers,
                      "heads": heads, "kernel": kernel, "dropout": dropout}
        self.n_symbols, self.n_words, self.d = n_symbols, n_words, d
        self.mask_id = n_symbols                      # one extra symbol: [MASK]
        self.emb = FactorizedEmbedding(n_symbols + 1, n_roles, d)
        self.blocks = nn.ModuleList([ConformerBlock(d, heads, kernel, dropout=dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.sym_head = nn.Linear(d, n_symbols)
        self.word_head = nn.Linear(d, n_words)

    def forward(self, tok: dict, x_mask: torch.Tensor) -> torch.Tensor:
        h = self.emb(tok) * x_mask[..., None]
        for blk in self.blocks:
            h = blk(h, x_mask)
        return self.norm(h) * x_mask[..., None]

    def heads(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sym_head(h), self.word_head(h)

    def arch(self) -> dict:
        return dict(self._arch)


def build_bert(arch: dict) -> SyllableBERT:
    return SyllableBERT(**arch)


HEADS = ("sym_head.", "word_head.")


def load_bert(path: str | Path) -> tuple[SyllableBERT, dict]:
    """-> (model, checkpoint dict with 'arch', 'words', 'symbols', ...). An exported
    BERT (export_bert) has no pretraining heads; they stay at their initial values."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_bert(ck["arch"])
    sd = {k: v.float() for k, v in ck["model"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or any(not k.startswith(HEADS) for k in missing):
        raise RuntimeError(f"{path}: not a MeiteiLon-BERT checkpoint ({missing[:3]}, {unexpected[:3]})")
    return model, ck


def export_bert(src: str | Path, dst: str | Path) -> dict:
    """The encoder of a pretraining checkpoint in float16, without the pretraining
    heads: what the TTS model uses (about 7 MB)."""
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out = {"arch": ck["arch"], "model": {k: v.half() for k, v in ck["model"].items() if not k.startswith(HEADS)},
           "words": ck.get("words"), "step": ck.get("step"), "eval": ck.get("eval"), "corpus": ck.get("corpus")}
    torch.save(out, dst)
    return out


class FrozenBERTFeatures(nn.Module):
    """The frozen BERT plus a trainable, zero-initialized projection to d_model."""

    def __init__(self, arch: dict, d_model: int, path: str | None = None):
        super().__init__()
        # Training reads the weights from `path`; a saved TTS model carries them in its own
        # state dict, so when rebuilding one the file may be missing or another BERT.
        bert = load_bert(path)[0] if path and Path(path).exists() else None
        self.bert = bert if bert is not None and bert.arch() == dict(arch) else build_bert(arch)
        self.bert.sym_head = self.bert.word_head = None   # pretraining heads: not used here
        for p in self.bert.parameters():
            p.requires_grad_(False)
        self.proj = nn.Linear(arch["d"], d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.bert.eval()                              # frozen: no dropout either
        return self

    def forward(self, tok: dict, x_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = self.bert(tok, x_mask)
        return self.proj(h)
