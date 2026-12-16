"""Choose between calibrated models (and vocoders) on validation sentences, by the tuner's own rule.

    python scripts/choose_model.py --data_dir data/rasa_mni --out runs/polish/choice.json \
        trained=runs/final/best_asr.pt refit50k=runs/polish/refit_50k.pt \
        refit150k=runs/polish/refit_150k.pt
    python scripts/choose_model.py ... trained=runs/final/best_asr.pt \
        finetuned=runs/final/best_asr.pt@runs/bigvgan_gta/g_05050000

Each candidate is NAME=CHECKPOINT, or NAME=CHECKPOINT@GENERATOR for a fine-tuned BigVGAN generator.
Every candidate speaks the same validation sentences as `calibrate --tune` (the same seed), with its
own calibrated sampling and the same noise. A Manipuri speech recognizer transcribes them and UTMOS
rates them. The rule is the tuner's (docs/ARCHITECTURE.md, section 3.8): the lowest character error
rate, unless a candidate within --tolerance of it is more natural by --utmos_margin and by more than
two standard errors of the paired per-sentence differences. Ties go to the earlier candidate, so
list the current model first.

The choice and every candidate's scores go to --out (JSON). The test sentences of the benchmark are
not used, so the benchmark stays a fair measure of the chosen model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meiteilon.calibrate import utmos_gain_is_real  # noqa: E402


def choose(scores: list[dict], tolerance: float, utmos_margin: float) -> dict:
    """The lowest CER (earliest on ties), unless one within `tolerance` is measurably more natural."""
    best = min(scores, key=lambda r: (r["cer"], scores.index(r)))
    better = [r for r in scores if r is not best and r["cer"] <= best["cer"] + tolerance
              and utmos_gain_is_real(r, best, utmos_margin)]
    return max(better, key=lambda r: (r["utmos"], -r["cer"])) if better else best


def parse(spec: str) -> tuple[str, str, str | None]:
    name, _, rest = spec.partition("=")
    if not rest:
        raise SystemExit(f"expected NAME=CHECKPOINT[@GENERATOR], got {spec!r}")
    ckpt, _, gen = rest.partition("@")
    return name, ckpt, gen or None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+", help="NAME=CHECKPOINT or NAME=CHECKPOINT@GENERATOR")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n_utts", type=int, default=40, help="as calibrate --tune_utts")
    ap.add_argument("--seed", type=int, default=0, help="as calibrate --seed")
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--utmos_margin", type=float, default=0.05)
    ap.add_argument("--asr", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch

    from meiteilon.asr import ASR_REPO, ManipuriASR, error_counts, pooled
    from meiteilon.data.dataset import TTSDataset
    from meiteilon.frontend.tokenizer import Tokenizer
    from meiteilon.mos import UTMOS, to16k
    from meiteilon.synthesize import MeiteiLonTTS
    from meiteilon.utils import default_device

    device = str(torch.device(args.device) if args.device else default_device())
    asr, utmos = ManipuriASR(args.asr or ASR_REPO), UTMOS(device=device)
    scores, rows = [], None
    for spec in args.candidates:
        name, ckpt, gen = parse(spec)
        tts = MeiteiLonTTS(ckpt, vocoder_generator=gen, device=device)
        if rows is None:   # the sentences calibrate --tune used (its seed + 1)
            ds = TTSDataset(args.data_dir, args.split, Tokenizer(tts.meta["tokenizer"]), tts.meta,
                            min_pause_frames=tts.model.min_pause_frames)
            rows = [ds.rows[int(i)] for i in np.random.default_rng(args.seed + 1).permutation(len(ds))[: args.n_utts]]
        counts, mos = [], []
        for r in rows:
            wav, sr = tts(r["text"], speaker=r["speaker"], style=r["style"], seed=1234)
            counts.append(error_counts(r["text"], asr.transcribe(wav, sr)))
            mos.append(utmos(to16k(wav, sr)))
        res = {"name": name, "ckpt": ckpt, "generator": gen, **pooled(counts), "utmos": float(np.mean(mos)),
               "utmos_each": [round(float(m), 4) for m in mos]}
        print(f"[choose] {name}: CER {res['cer']:.4f} WER {res['wer']:.4f} UTMOS {res['utmos']:.3f}", flush=True)
        scores.append(res)
        del tts
    pick = choose(scores, args.tolerance, args.utmos_margin)
    first = scores[0]
    d = np.asarray(pick["utmos_each"]) - np.asarray(first["utmos_each"])
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    print(f"[choose] chosen: {pick['name']} (CER {pick['cer']:.4f}, UTMOS {pick['utmos']:.3f}; against "
          f"{first['name']}: UTMOS {d.mean():+.3f} ± {se:.3f})")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"chosen": pick["name"], "ckpt": pick["ckpt"], "generator": pick["generator"],
                               "tolerance": args.tolerance, "utmos_margin": args.utmos_margin,
                               "n_utts": len(rows), "split": args.split, "scores": scores},
                              ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
