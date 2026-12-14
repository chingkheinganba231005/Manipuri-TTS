"""Download and preprocess the Manipuri part of ai4bharat/Rasa.

    python -m meiteilon.data.prepare_rasa --out /content/data/rasa_mni --workers 12

Steps
  1. Download Manipuri/*.parquet from the Hugging Face Hub (gated: accept the
     dataset terms on its page once and pass a token, or log in).
  2. For every utterance: decode, downmix, resample 48 kHz -> 24 kHz, trim
     leading/trailing silence only, write a 16-bit WAV, a float16 log-mel
     (BigVGAN-v2 24 kHz / 100-band settings) and an F0 track on the same frames.
  3. Normalize text, drop utterances the frontend cannot read, split off a
     validation set (stratified by speaker and style) and keep the official
     test split as the test set.
  4. Write train/val/test manifests, feature statistics and a text audit.

The run is resumable: finished parquet shards are skipped.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..audio import (F0_METHODS, MelConfig, decode_audio, extract_f0, f0_range, guard_clipping, mel_spectrogram,
                     resample, trim_edges)
from ..frontend import charset as cs
from ..frontend.tokenizer import Tokenizer

REPO_ID = "ai4bharat/Rasa"
CONFIG = "Manipuri"
EMOTION_STYLES = ("ANGER", "ANGRY", "HAPPY", "SAD", "FEAR", "DISGUST", "SURPRISE")


def is_emotional(style: str) -> bool:
    s = str(style).upper()
    return any(e in s for e in EMOTION_STYLES)


def speaker_of(gender: str, filename: str) -> str:
    g = str(gender or "").strip().upper()
    if g.startswith("F"):
        return "F"
    if g.startswith("M"):
        return "M"
    parts = str(filename).split("_")  # MNI_M_SURPRISE_00086
    return parts[1].upper() if len(parts) > 1 else "U"


def download(out_dir: Path, token: str | None) -> Path:
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=REPO_ID, repo_type="dataset", allow_patterns=[f"{CONFIG}/*.parquet"],
                             local_dir=str(out_dir / "raw"), token=token)
    return Path(path) / CONFIG


# ---------------------------------------------------------------------------------
# Per-shard worker
# ---------------------------------------------------------------------------------

def _process_shard(job: tuple) -> tuple[str, int, int]:
    parquet_path, out_dir, mel_cfg_dict, f0_method, max_rows = job
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch

    torch.set_num_threads(1)
    out_dir = Path(out_dir)
    cfg = MelConfig(**mel_cfg_dict)
    split = Path(parquet_path).name.split("-")[0]  # train-00003-of-00025.parquet
    shard_manifest = out_dir / "shards" / (Path(parquet_path).stem + ".jsonl")
    if shard_manifest.exists():
        return str(parquet_path), 0, 0

    rows, failed = [], 0
    pf = pq.ParquetFile(parquet_path)
    columns = [c for c in ("filename", "text", "gender", "style", "audio") if c in pf.schema_arrow.names]
    seen = 0
    for batch in pf.iter_batches(batch_size=32, columns=columns):
        for rec in batch.to_pylist():
            if max_rows and seen >= max_rows:
                break
            seen += 1
            try:
                uid = str(rec.get("filename") or "").replace(".wav", "") or f"{Path(parquet_path).stem}_{seen}"
                audio = rec["audio"]
                wav, sr = decode_audio(audio["bytes"])
                wav = resample(wav, sr, cfg.sample_rate)
                wav = guard_clipping(trim_edges(wav, cfg.sample_rate))
                # Whole number of hops: frames == len(wav) / hop exactly, which BigVGAN's
                # fine-tuning loader asserts for <mel, audio> pairs.
                wav = np.ascontiguousarray(wav[: len(wav) // cfg.hop_length * cfg.hop_length])
                wav_t = torch.from_numpy(wav)
                mel = mel_spectrogram(wav_t, cfg)[0].numpy().astype(np.float16)  # [n_mels, T]
                speaker = speaker_of(rec.get("gender"), uid)
                lo, hi = f0_range(speaker)
                f0 = extract_f0(wav, cfg, f0_floor=lo, f0_ceil=hi, method=f0_method)
                T = min(mel.shape[1], len(f0))
                mel, f0 = mel[:, :T], f0[:T]
                rel = {"wav": f"wavs/{uid}.wav", "mel": f"mels/{uid}.npy", "f0": f"f0/{uid}.npy"}
                sf.write(out_dir / rel["wav"], wav, cfg.sample_rate, subtype="PCM_16")
                np.save(out_dir / rel["mel"], mel)
                np.save(out_dir / rel["f0"], f0.astype(np.float32))
                rows.append({
                    "id": uid, "speaker": speaker, "style": str(rec.get("style") or "NONE"),
                    "text": str(rec.get("text") or ""), "orig_split": split,
                    "duration": round(len(wav) / cfg.sample_rate, 3), "frames": int(T), **rel,
                })
            except Exception as e:  # keep going; report at the end
                failed += 1
                with open(out_dir / "shards" / "errors.log", "a") as fh:
                    fh.write(f"{parquet_path}\t{rec.get('filename')}\t{type(e).__name__}: {e}\n")
        if max_rows and seen >= max_rows:
            break
    tmp = shard_manifest.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, shard_manifest)
    return str(parquet_path), len(rows), failed


# ---------------------------------------------------------------------------------
# Finalize: text checks, splits, stats, audit
# ---------------------------------------------------------------------------------

def _read_rows(out_dir: Path) -> list[dict]:
    rows = []
    for p in sorted((out_dir / "shards").glob("*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def _stratified_val(train_rows: list[dict], frac: float, seed: int) -> set[str]:
    groups: dict[tuple, list[str]] = defaultdict(list)
    for r in train_rows:
        groups[(r["speaker"], r["style"])].append(r["id"])
    rng = random.Random(seed)
    val: set[str] = set()
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        k = max(1, round(frac * len(ids))) if len(ids) >= 20 else 0
        val.update(ids[:k])
    if not val and len(train_rows) >= 10:
        # small subsets (quick tests): no group is large enough, so sample from all rows
        ids = sorted(r["id"] for r in train_rows)
        rng.shuffle(ids)
        val.update(ids[: max(2, round(frac * len(ids)))])
    return val


def finalize(out_dir: Path, min_dur: float, max_dur: float, val_frac: float, seed: int,
             f0_method: str = "praat") -> dict:
    rows = _read_rows(out_dir)
    if not rows:
        raise RuntimeError(f"no processed rows under {out_dir / 'shards'}")
    tok = Tokenizer("parser")
    audit_chars: Counter = Counter()
    unknown: Counter = Counter()
    drop_reasons: Counter = Counter()
    lum_count = digit_rows = 0
    kept = []
    for r in rows:
        text = r["text"]
        audit_chars.update(text)
        if any(ch in cs.MEETEI_DIGITS or ch.isdigit() for ch in text):
            digit_rows += 1
        lum_count += text.count(cs.LUM_IYEK)
        ts = tok(text)
        unknown.update(ts.normalized.unknown)
        reason = None
        if not (min_dur <= r["duration"] <= max_dur):
            reason = "duration"
        elif not ts.words:
            reason = "no_words"
        elif sum(ts.normalized.unknown.values()) > 0:
            reason = "unknown_chars"
        elif r["frames"] < len(ts):
            reason = "too_few_frames"
        if reason:
            drop_reasons[reason] += 1
            continue
        r["n_tokens"] = len(ts)
        r["n_syllables"] = ts.n_syllables
        r["normalized"] = ts.normalized.to_string()
        kept.append(r)

    train_rows = [r for r in kept if r["orig_split"] == "train"]
    test_rows = [r for r in kept if r["orig_split"] == "test"]
    val_ids = _stratified_val(train_rows, val_frac, seed)
    splits = {
        "train": [r for r in train_rows if r["id"] not in val_ids],
        "val": [r for r in train_rows if r["id"] in val_ids],
        "test": test_rows,
    }
    for name, rs in splits.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in sorted(rs, key=lambda x: x["id"]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = compute_stats(out_dir, splits["train"])
    stats["speakers"] = sorted({r["speaker"] for r in kept})
    stats["styles"] = sorted({r["style"] for r in kept})
    stats["emotional_styles"] = [s for s in stats["styles"] if is_emotional(s)]
    stats["f0_method"] = f0_method
    stats["counts"] = {
        name: {
            "utterances": len(rs),
            "hours": round(sum(r["duration"] for r in rs) / 3600, 2),
            "by_speaker": dict(Counter(r["speaker"] for r in rs)),
            "by_style": dict(Counter(r["style"] for r in rs)),
        } for name, rs in splits.items()
    }
    stats["dropped"] = dict(drop_reasons)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=1)

    write_text_audit(out_dir / "text_audit.txt", audit_chars, unknown, drop_reasons, lum_count, digit_rows, len(rows))
    return stats


def compute_stats(out_dir: Path, train_rows: list[dict]) -> dict:
    """Per-bin mel mean/std and per-speaker log-F0 mean/std over the train set."""
    s1 = s2 = None
    count = 0
    lf0: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    for r in train_rows:
        mel = np.load(out_dir / r["mel"]).astype(np.float64)
        s1 = mel.sum(1) if s1 is None else s1 + mel.sum(1)
        s2 = (mel ** 2).sum(1) if s2 is None else s2 + (mel ** 2).sum(1)
        count += mel.shape[1]
        f0 = np.load(out_dir / r["f0"])
        v = np.log(f0[f0 > 0])
        acc = lf0[r["speaker"]]
        acc[0] += float(v.sum())
        acc[1] += float((v ** 2).sum())
        acc[2] += int(len(v))
    mean = s1 / count
    std = np.sqrt(np.maximum(s2 / count - mean ** 2, 1e-8))
    spk = {}
    for k, (a, b, n) in lf0.items():
        m = a / max(n, 1)
        spk[k] = {"lf0_mean": m, "lf0_std": float(np.sqrt(max(b / max(n, 1) - m * m, 1e-8))),
                  "voiced_frames": n, "median_f0_hz_approx": float(np.exp(m))}
    return {"mel_mean": mean.tolist(), "mel_std": std.tolist(), "train_frames": int(count), "f0": spk}


def write_text_audit(path: Path, chars: Counter, unknown: Counter, drops: Counter, lum: int,
                     digit_rows: int, n_rows: int) -> None:
    import unicodedata as ud
    lines = [f"rows: {n_rows}", f"rows with digits: {digit_rows}", f"lum iyek marks: {lum}",
             f"dropped: {dict(drops)}", "", "== unknown characters (not spoken)"]
    for ch, n in unknown.most_common(60):
        lines.append(f"U+{ord(ch):04X} {ch!r} {n} {ud.name(ch, '?')}")
    lines += ["", "== full character inventory"]
    for ch, n in sorted(chars.items(), key=lambda x: ord(x[0])):
        lines.append(f"U+{ord(ch):04X} {ch!r} {n} {ud.name(ch, '?')}")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (use fast local disk)")
    ap.add_argument("--parquet_dir", default=None, help="already downloaded Manipuri parquet folder")
    ap.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--f0_method", choices=list(F0_METHODS), default="praat",
                    help="praat: fast and accurate (default); harvest: WORLD, ~100x slower")
    ap.add_argument("--max_rows_per_shard", type=int, default=0, help="for quick tests")
    ap.add_argument("--min_dur", type=float, default=0.6)
    ap.add_argument("--max_dur", type=float, default=20.0)
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    if args.f0_method != "praat" and importlib.util.find_spec("pyworld") is None:
        raise SystemExit(f"--f0_method {args.f0_method} needs pyworld: pip install -e .[world]")

    out = Path(args.out)
    for d in ("wavs", "mels", "f0", "shards"):
        (out / d).mkdir(parents=True, exist_ok=True)
    pq_dir = Path(args.parquet_dir) if args.parquet_dir else download(out, args.hf_token)
    shards = sorted(pq_dir.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no .parquet files in {pq_dir}")
    print(f"{len(shards)} parquet shards in {pq_dir}")
    jobs = [(str(p), str(out), MelConfig().to_dict(), args.f0_method, args.max_rows_per_shard) for p in shards]
    t0 = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        for i, (path, n, failed) in enumerate(pool.imap_unordered(_process_shard, jobs), 1):
            print(f"[{i}/{len(jobs)}] {Path(path).name}: {n} utterances, {failed} failed "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    stats = finalize(out, args.min_dur, args.max_dur, args.val_frac, args.seed, args.f0_method)
    print(json.dumps(stats["counts"], indent=1, ensure_ascii=False))
    print("dropped:", stats["dropped"])
    print("speakers:", stats["speakers"], "styles:", stats["styles"])


if __name__ == "__main__":
    main()
