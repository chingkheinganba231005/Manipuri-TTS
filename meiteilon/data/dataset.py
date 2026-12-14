"""Dataset, collate function and frame-budget batch sampler."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..audio import interpolate_lf0
from ..frontend.tokenizer import Tokenizer

TOKEN_KEYS = ("sym", "role", "sylpos", "tone_mark", "syl_idx")


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class TTSDataset(Dataset):
    def __init__(self, data_dir: str | Path, split: str, tokenizer: Tokenizer, stats: dict,
                 tone_labels: dict | None = None, rows: list[dict] | None = None):
        self.root = Path(data_dir)
        self.rows = rows if rows is not None else read_manifest(self.root / f"{split}.jsonl")
        self.tok = tokenizer
        self.mel_mean = torch.tensor(stats["mel_mean"], dtype=torch.float32)[:, None]
        self.mel_std = torch.tensor(stats["mel_std"], dtype=torch.float32)[:, None]
        self.f0_stats = stats["f0"]
        self.spk2id = {s: i for i, s in enumerate(stats["speakers"])}
        self.style2id = {s: i for i, s in enumerate(stats["styles"])}
        self.tone_labels = tone_labels or {}
        self._cache: dict[int, dict] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def lengths(self) -> list[int]:
        return [int(r["frames"]) for r in self.rows]

    def tokens(self, i: int) -> dict:
        if i not in self._cache:
            ts = self.tok(self.rows[i]["text"])
            self._cache[i] = {k: torch.from_numpy(v) for k, v in ts.as_dict().items() if k in TOKEN_KEYS}
            self._cache[i]["n_syllables"] = ts.n_syllables
        return self._cache[i]

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        tok = self.tokens(i)
        mel = torch.from_numpy(np.load(self.root / r["mel"]).astype(np.float32))
        mel = (mel - self.mel_mean) / self.mel_std
        f0 = np.load(self.root / r["f0"])[: mel.shape[1]]
        lf0, vuv = interpolate_lf0(f0)
        st = self.f0_stats.get(r["speaker"]) or next(iter(self.f0_stats.values()))
        lf0n = (lf0 - st["lf0_mean"]) / st["lf0_std"] if vuv.any() else np.zeros_like(lf0)
        n_syl = tok["n_syllables"]
        tone = np.full(n_syl, -1, dtype=np.int64)
        labels = self.tone_labels.get(r["id"])
        if labels is not None and len(labels) == n_syl:
            tone[:] = labels
        return {
            "id": r["id"], "tokens": {k: tok[k] for k in TOKEN_KEYS}, "n_syllables": n_syl,
            "mel": mel, "lf0": torch.from_numpy(lf0n.astype(np.float32)), "vuv": torch.from_numpy(vuv),
            "speaker": self.spk2id.get(r["speaker"], 0), "style": self.style2id.get(r["style"], 0),
            "tone": torch.from_numpy(tone),
        }


def collate(items: list[dict]) -> dict:
    B = len(items)
    x_len = torch.tensor([len(it["tokens"]["sym"]) for it in items])
    y_len = torch.tensor([it["mel"].shape[1] for it in items])
    N, T = int(x_len.max()), int(y_len.max())
    S = max(1, max(it["n_syllables"] for it in items))
    n_mels = items[0]["mel"].shape[0]
    tokens = {k: torch.zeros(B, N, dtype=torch.long) for k in TOKEN_KEYS}
    tokens["syl_idx"].fill_(-1)
    mel = torch.zeros(B, n_mels, T)
    lf0 = torch.zeros(B, T)
    vuv = torch.zeros(B, T, dtype=torch.bool)
    tone = torch.full((B, S), -1, dtype=torch.long)
    for b, it in enumerate(items):
        n, t = int(x_len[b]), int(y_len[b])
        for k in TOKEN_KEYS:
            tokens[k][b, :n] = it["tokens"][k]
        mel[b, :, :t] = it["mel"]
        lf0[b, :t] = it["lf0"][:t]
        vuv[b, :t] = it["vuv"][:t]
        tone[b, : it["n_syllables"]] = it["tone"]
    return {
        "ids": [it["id"] for it in items], "tokens": tokens, "x_lengths": x_len, "y_lengths": y_len,
        "mel": mel, "lf0": lf0, "vuv": vuv, "tone": tone,
        "n_syllables": torch.tensor([it["n_syllables"] for it in items]),
        "speaker": torch.tensor([it["speaker"] for it in items]),
        "style": torch.tensor([it["style"] for it in items]),
    }


def to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = {kk: vv.to(device, non_blocking=True) for kk, vv in v.items()}
        else:
            out[k] = v
    return out


class FrameBudgetSampler(Sampler):
    """Batches of similar length whose padded size stays under a frame budget."""

    def __init__(self, lengths: list[int], max_frames: int, shuffle: bool = True, seed: int = 0):
        self.lengths = lengths
        self.max_frames = max_frames
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        jitter = [rng.random() for _ in self.lengths] if self.shuffle else [0.0] * len(self.lengths)
        order = sorted(range(len(self.lengths)), key=lambda i: (self.lengths[i] + 30 * jitter[i]))
        batches, cur, cur_max = [], [], 0
        for i in order:
            L = self.lengths[i]
            if cur and max(cur_max, L) * (len(cur) + 1) > self.max_frames:
                batches.append(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, L)
        if cur:
            batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches())
