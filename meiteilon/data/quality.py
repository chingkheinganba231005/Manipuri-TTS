"""Quality labels for quality-conditioned training.

    python -m meiteilon.data.quality --data_dir data/rasa_mni      # writes data_dir/quality.json

Every recording of the corpus is scored with UTMOS (predicted naturalness,
`meiteilon.mos`); on a GPU the 26k Rasa clips take minutes. Training turns the
scores into a few classes that the mel decoder is conditioned on
(`model.quality_bins`), and synthesis asks for the best class, so the model
can speak like its best recordings rather than their average.

A raw score mixes up things the model is told anyway or should not change:
the emotional styles score lower than read speech, and UTMOS gives long clips
lower scores (on 300 Rasa training clips the correlation with duration is
-0.38). So the class is taken from what is left of the score after the mean
of its speaker and style and a common slope on log duration are taken out:
how good the clip is for what it is. The classes are quantiles of that
residual over the training set; 0 stands for "unknown" (no score, or dropped
in training so the decoder also learns without a class).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

QUALITY_FILE = "quality.json"


def residual_quality(rows: list[dict], scores: dict[str, float]) -> dict[str, float]:
    """Score minus the mean of its (speaker, style) group and a common slope on log duration
    (fitted on these rows) -> {id: residual} for the rows that have a score."""
    rs = [r for r in rows if r["id"] in scores]
    if not rs:
        return {}
    key = [(r.get("speaker"), r.get("style")) for r in rs]
    u = np.array([scores[r["id"]] for r in rs], np.float64)
    ld = np.log(np.array([max(float(r.get("duration", 1.0)), 0.1) for r in rs], np.float64))
    groups: dict = {}
    for i, k in enumerate(key):
        groups.setdefault(k, []).append(i)
    uc, lc = u.copy(), ld.copy()
    for idx in groups.values():
        uc[idx] -= u[idx].mean()
        lc[idx] -= ld[idx].mean()
    slope = float((uc * lc).sum() / (lc * lc).sum()) if (lc * lc).sum() > 0 else 0.0
    res = uc - slope * lc
    return {r["id"]: float(v) for r, v in zip(rs, res)}


def quality_classes(rows: list[dict], scores: dict[str, float], n_bins: int,
                    edges: list[float] | None = None) -> tuple[dict[str, int], list[float]]:
    """Class 1..n_bins of every scored row (quantiles of the residual; `edges` from the training set
    can be given for another split) and the n_bins - 1 inner edges. Unscored rows are left out (class 0)."""
    res = residual_quality(rows, scores)
    if not res or n_bins < 1:
        return {}, list(edges or [])
    if edges is None:
        v = np.array(list(res.values()))
        edges = [float(e) for e in np.quantile(v, np.arange(1, n_bins) / n_bins)] if n_bins > 1 else []
    cls = {k: int(np.searchsorted(edges, v, side="right")) + 1 for k, v in res.items()}
    return cls, list(edges)


def load_scores(data_dir: str | Path) -> dict[str, float]:
    p = Path(data_dir) / QUALITY_FILE
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: float(v["utmos"] if isinstance(v, dict) else v) for k, v in d.items()
            if v is not None and not (isinstance(v, float) and math.isnan(v))}


def score_corpus(data_dir: str | Path, splits=("train", "val", "test"), device: str = "cpu",
                 save_every: int = 500, max_clips: int | None = None, seed: int = 0) -> dict:
    """UTMOS of every recording in the manifests (resumes from an existing quality.json).

    With `max_clips`, only that many, a random sample (the same for a given seed, so a larger
    `max_clips` later extends it); the others stay unscored and train as the class "unknown"."""
    import soundfile as sf

    from ..mos import UTMOS, to16k
    from .dataset import read_manifest
    root = Path(data_dir)
    out_path = root / QUALITY_FILE
    done = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    rows = [r for s in splits if (root / f"{s}.jsonl").exists() for r in read_manifest(root / f"{s}.jsonl")]
    if max_clips is not None:
        rows = [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))[:max_clips]]
    todo = [r for r in rows if r["id"] not in done and (root / r["wav"]).exists()]
    if not todo:
        return done
    utmos = UTMOS(device=device)
    for i, r in enumerate(todo, 1):
        x, sr = sf.read(root / r["wav"], dtype="float32")
        done[r["id"]] = round(utmos(to16k(x, sr)), 4)
        if i % save_every == 0 or i == len(todo):
            out_path.write_text(json.dumps(done), encoding="utf-8")
            print(f"[quality] {i}/{len(todo)} scored", flush=True)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--max", type=int, default=None,
                    help="score only this many clips, a fixed random sample (for a CPU; the rest train as 'unknown')")
    ap.add_argument("--save_every", type=int, default=500)
    a = ap.parse_args()
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    scores = score_corpus(a.data_dir, a.splits, dev, a.save_every, a.max)
    v = np.array(list(scores.values()))
    if len(v):
        print(f"[quality] {len(v)} clips: UTMOS mean {v.mean():.2f}, sd {v.std():.2f}, "
              f"10th-90th percentile {np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f}")


if __name__ == "__main__":
    main()
