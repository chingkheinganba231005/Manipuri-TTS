"""Calibrate a trained model's timing on held-out recordings (no training).

    python -m meiteilon.calibrate --ckpt runs/final/best_asr.pt --data_dir data/rasa_mni

Two biases of the timing predictors, measured on validation recordings and
corrected after training:

- Syllable durations. The duration predictor regresses log durations, so it
  learns their conditional median (the geometric mean), which lies below the
  arithmetic mean: synthesized speech comes out too fast. `dur_scale` is the
  factor that makes the predicted frames of the tokens that cannot hold a pause
  (after rounding up, as in synthesis) add up to the aligned frames.
- Pauses. Taking the most likely gap class at every space gives fewer pauses
  than the speakers make: for most spaces "none" is the single most likely
  class even where a pause is quite likely. `break_bias` shifts the break
  logits, separately for spaces and for punctuation, until every class is
  predicted as often as it occurs in the aligned recordings (prior matching).

With --tune (needs the [asr] extra and the vocoder) the decoder's sampling is
chosen too: validation sentences are synthesized at every temperature (and,
for a model trained with condition dropout, every guidance strength) of a
small grid, transcribed by the Manipuri speech recognizer and scored by
UTMOS, and the setting with the lowest character error rate is kept, unless
another within --tolerance of its CER sounds measurably more natural: its UTMOS
is higher by --utmos_margin or more, and by more than twice the standard error
of the sentence-by-sentence differences (the same sentences and seed are used
for every setting, so the comparison is paired). Then the most natural of
those wins. Noise is not assumed to sound better: on the small CPU model it
did not (benchmark UTMOS 2.67 at temperature 0.3 and at 0.667) while it cost
intelligibility (CER 0.117 against 0.134). The paired test is needed because
UTMOS differences between sampling settings are small: on 30 validation
sentences temperature 0.667 scored 0.064 higher, 1.6 standard errors, and on
the 40 benchmark sentences the gain was 0.006. A low temperature makes an undertrained decoder
far more intelligible, a well-trained one much less so, which is why the
choice is made per checkpoint. For a model trained with quality classes
(model.quality_bins) the same sentences are then spoken as "unknown" and as
the top two classes, and the class with the highest UTMOS whose CER stays
within --tolerance of "unknown" and whose UTMOS gain over "unknown" passes the
same paired test is kept (otherwise "unknown").

The result goes into the checkpoint (meta["calibration"], the checkpoint is
rewritten in place unless --out is given); meiteilon.synthesize and
meiteilon.evaluate apply it by default (--no_calibration turns the timing
off; explicit --temperature or --guidance override the tuned values).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .data.dataset import TTSDataset, collate, to_device
from .frontend.tokenizer import R_BREAK, Tokenizer
from .model.modules import sequence_mask
from .model.phrasing import boundary_mask, break_names, break_targets, pause_holders
from .utils import default_device, load_checkpoint, load_model

MIN_GAPS = 20  # fewer boundary tokens of a kind than this: no bias for that kind


@torch.no_grad()
def collect(model, dataset: TTSDataset, indices, device, mas_backend: str = "auto") -> dict:
    """Predicted and aligned timing of these utterances (breaks teacher-forced, as in training)."""
    pred, true = [], []
    logits, classes, punct = [], [], []
    for i in indices:
        b = to_device(collate([dataset[int(i)]]), device)
        tok = b["tokens"]
        mas = model.align(b, mas_backend).float()
        x_mask = sequence_mask(b["x_lengths"], tok["sym"].shape[1])
        g = model.global_cond(b["speaker"], b["style"])
        h, _ = model.encoder(tok, x_mask, g)
        e = 0.0
        if model.breaks is not None:
            bnd = boundary_mask(tok, x_mask)
            brk = break_targets(mas, bnd, model.frame_ms, model.cfg.break_ms)
            logits.append(model.breaks(h, x_mask, g)[bnd].float().cpu())
            classes.append(brk[bnd].cpu())
            punct.append((tok["role"] == R_BREAK)[bnd].cpu())
            e = model.phrase(tok, x_mask, bnd, brk)
        logw = model.duration((h + e).to(h.dtype), x_mask, g)
        speech = x_mask & ~pause_holders(tok, x_mask)
        pred.append(torch.exp(logw.float())[speech].cpu())
        true.append(mas[speech].cpu())
    out = {"pred": torch.cat(pred), "true": torch.cat(true)}
    if logits:
        out.update(logits=torch.cat(logits), classes=torch.cat(classes), punct=torch.cat(punct))
    return out


def fit_dur_scale(pred: torch.Tensor, true: torch.Tensor) -> float:
    """c with sum(ceil(pred * c)) = sum(true): the frames synthesis would produce match the recordings."""
    target = float(true.sum())
    lo, hi = 0.25, 4.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if float(torch.ceil(pred * mid).sum()) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def class_freq(cls: torch.Tensor, n: int) -> torch.Tensor:
    f = torch.bincount(cls, minlength=n).float() + 1.0
    return f / f.sum()


def fit_break_bias(logits: torch.Tensor, classes: torch.Tensor, iters: int = 300) -> torch.Tensor:
    """Logit offsets (class 0 fixed at 0) whose argmax predicts every class as often as it occurs."""
    n = logits.shape[1]
    f_true = class_freq(classes, n)
    b = torch.zeros(n)
    best_err, best = float("inf"), b.clone()
    for _ in range(iters):
        f_pred = class_freq((logits + b).argmax(1), n)
        err = float((f_pred - f_true).abs().sum())
        if err < best_err - 1e-9:
            best_err, best = err, b.clone()
        b = b + 0.5 * (f_true.log() - f_pred.log())
    return best - best[0]


def pause_f1(pred: torch.Tensor, true: torch.Tensor) -> float:
    tp = float(((pred > 0) & (true > 0)).sum())
    fp, fn = float(((pred > 0) & (true == 0)).sum()), float(((pred == 0) & (true > 0)).sum())
    return 2 * tp / max(1.0, 2 * tp + fp + fn)


def fit_calibration(data: dict, n_classes: int) -> tuple[dict, dict]:
    """-> (calibration for meta, report)."""
    scale = fit_dur_scale(data["pred"], data["true"])
    report = {"speech_frames_aligned": int(data["true"].sum()),
              "speech_frames_predicted_ratio": round(float(torch.ceil(data["pred"]).sum() / data["true"].sum()), 4),
              "dur_scale": round(scale, 4)}
    calib = {"dur_scale": round(scale, 4)}
    if "logits" in data:
        names = break_names(n_classes)
        bias = torch.zeros(2, n_classes)
        for k, kind in enumerate(("spaces", "punctuation")):
            sel = data["punct"] == bool(k)
            if int(sel.sum()) < MIN_GAPS:
                continue
            lg, cls = data["logits"][sel], data["classes"][sel]
            bias[k] = fit_break_bias(lg, cls)
            before, after = lg.argmax(1), (lg + bias[k]).argmax(1)
            freq = lambda c: [round(float(v), 3) for v in torch.bincount(c, minlength=n_classes).float() / len(c)]
            report[kind] = {"n": int(sel.sum()), "classes": list(names), "aligned": freq(cls),
                            "predicted_before": freq(before), "predicted_after": freq(after),
                            "accuracy_before": round(float((before == cls).float().mean()), 4),
                            "accuracy_after": round(float((after == cls).float().mean()), 4),
                            "pause_f1_before": round(pause_f1(before, cls), 4),
                            "pause_f1_after": round(pause_f1(after, cls), 4),
                            "bias": [round(float(v), 4) for v in bias[k]]}
        calib["break_bias"] = [[round(float(v), 4) for v in row] for row in bias]
    return calib, report


def synthesis_calibration(meta: dict, device=None) -> dict:
    """Keyword arguments for MeiteiLonModel.synthesize from meta["calibration"] (empty without one)."""
    c = meta.get("calibration")
    if not c:
        return {}
    out = {"dur_scale": float(c.get("dur_scale", 1.0))}
    if c.get("break_bias") is not None:
        out["break_bias"] = torch.tensor(c["break_bias"], dtype=torch.float32, device=device)
    return out


def tuned_sampling(meta: dict) -> dict:
    """Decoder sampling chosen by --tune (temperature, guidance, quality class), empty without one."""
    c = meta.get("calibration") or {}
    out = {k: float(c[k]) for k in ("temperature", "guidance") if c.get(k) is not None}
    if c.get("quality") is not None:
        out["quality"] = int(c["quality"])
    return out


def utmos_gain_is_real(r: dict, best: dict, margin: float, n_se: float = 2.0) -> bool:
    """Is r's UTMOS higher than best's by `margin` or more, and (when both carry per-sentence scores of
    the same sentences) by more than `n_se` standard errors of the paired differences?"""
    gain = r["utmos"] - best["utmos"]
    if gain < margin:
        return False
    a, b = r.get("utmos_each"), best.get("utmos_each")
    if not a or not b or len(a) != len(b) or len(a) < 2:
        return True
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bool(d.mean() > n_se * d.std(ddof=1) / np.sqrt(len(d)))


def pick_setting(scores: list[dict], tolerance: float, utmos_margin: float = 0.05) -> dict:
    """Lowest CER, unless a setting within `tolerance` of it sounds measurably more natural
    (`utmos_gain_is_real`): then the most natural of those. Without UTMOS scores, the lowest CER
    (ties: least guidance)."""
    best = min(scores, key=lambda r: (r["cer"], r["guidance"], r["temperature"]))
    if best.get("utmos") is None:
        return best
    better = [r for r in scores if r["cer"] <= best["cer"] + tolerance
              and r.get("utmos") is not None and utmos_gain_is_real(r, best, utmos_margin)]
    return max(better, key=lambda r: (r["utmos"], -r["cer"])) if better else best


def pick_quality(scores: list[dict], tolerance: float, utmos_margin: float = 0.0) -> dict:
    """Highest UTMOS among the quality classes whose CER is within tolerance of the "unknown" class's
    and whose UTMOS gain over "unknown" is real (`utmos_gain_is_real`); otherwise "unknown"."""
    base = next((r for r in scores if r["quality"] == 0), min(scores, key=lambda r: r["cer"]))
    ok = [r for r in scores if r is base or (r["cer"] <= base["cer"] + tolerance
                                             and utmos_gain_is_real(r, base, utmos_margin))]
    return max(ok, key=lambda r: (r["utmos"], -r["quality"]))


def tune_quality(ckpt: Path, rows: list[dict], classes, temperature: float, guidance: float, device,
                 asr_source=None) -> list[dict]:
    """CER and UTMOS of these sentences for each quality class at the chosen sampling setting."""
    from .asr import ASR_REPO, ManipuriASR, error_counts, pooled
    from .mos import UTMOS, to16k
    from .synthesize import MeiteiLonTTS
    tts = MeiteiLonTTS(ckpt, device=str(device))
    asr = ManipuriASR(asr_source or ASR_REPO)
    utmos = UTMOS(device=str(device))
    scores = []
    for q in classes:
        counts, mos = [], []
        for r in rows:
            wav, sr = tts(r["text"], speaker=r["speaker"], style=r["style"], temperature=temperature,
                          guidance=guidance, quality=q, seed=1234)
            counts.append(error_counts(r["text"], asr.transcribe(wav, sr)))
            mos.append(utmos(to16k(wav, sr)))
        res = {"quality": int(q), **pooled(counts), "utmos": float(np.mean(mos)),
               "utmos_each": [round(float(m), 4) for m in mos]}
        print(f"[tune] quality class {q}: CER {res['cer']:.4f} WER {res['wer']:.4f} UTMOS {res['utmos']:.3f}",
              flush=True)
        scores.append(res)
    return scores


def tune(ckpt: Path, rows: list[dict], temperatures, guidances, device, asr_source=None) -> list[dict]:
    """CER, WER and UTMOS of these validation sentences at every sampling setting (timing calibrated)."""
    from .asr import ASR_REPO, ManipuriASR, error_counts, pooled
    from .mos import UTMOS, to16k
    from .synthesize import MeiteiLonTTS
    tts = MeiteiLonTTS(ckpt, device=str(device))
    asr = ManipuriASR(asr_source or ASR_REPO)
    utmos = UTMOS(device=str(device))
    scores = []
    for t in temperatures:
        for w in guidances:
            counts, mos = [], []
            for r in rows:
                wav, sr = tts(r["text"], speaker=r["speaker"], style=r["style"], temperature=t, guidance=w, seed=1234)
                counts.append(error_counts(r["text"], asr.transcribe(wav, sr)))
                mos.append(utmos(to16k(wav, sr)))
            res = {"temperature": t, "guidance": w, **pooled(counts), "utmos": float(np.mean(mos)),
                   "utmos_each": [round(float(m), 4) for m in mos]}
            print(f"[tune] temperature {t} guidance {w}: CER {res['cer']:.4f} WER {res['wer']:.4f} "
                  f"UTMOS {res['utmos']:.3f}", flush=True)
            scores.append(res)
    return scores


def save_calibration(src: Path, out: Path, calib: dict) -> None:
    ck = load_checkpoint(src)
    ck["meta"]["calibration"] = calib
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--max_utts", type=int, default=400)
    ap.add_argument("--out", default=None, help="write the calibrated checkpoint here (default: in place)")
    ap.add_argument("--dry_run", action="store_true", help="print the calibration, write nothing")
    ap.add_argument("--tune", action="store_true", help="also pick the decoder's temperature and guidance by ASR")
    ap.add_argument("--tune_utts", type=int, default=40, help="validation sentences per sampling setting")
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.3, 0.5, 0.667, 0.8])
    ap.add_argument("--guidances", type=float, nargs="+", default=[0.0, 0.7, 1.5],
                    help="tried only for models trained with model.cfm_cond_drop > 0")
    ap.add_argument("--tolerance", type=float, default=0.01,
                    help="CER margin within which a measurably more natural setting (or quality class) wins")
    ap.add_argument("--utmos_margin", type=float, default=0.05,
                    help="how much higher a setting's UTMOS must be to beat the lowest CER")
    ap.add_argument("--asr", default=None, help="speech recognizer (default: meiteilon.asr.ASR_REPO)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else default_device()
    model, cfg, meta = load_model(args.ckpt, device)
    ds = TTSDataset(args.data_dir, args.split, Tokenizer(meta["tokenizer"]), meta,
                    min_pause_frames=model.min_pause_frames)
    order = np.random.default_rng(args.seed).permutation(len(ds))[: args.max_utts]
    data = collect(model, ds, order, device, cfg.train.mas_backend)
    n_classes = len(cfg.model.break_ms) + 1
    calib, report = fit_calibration(data, n_classes)
    calib.update({"split": args.split, "n_utts": len(order)})
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.dry_run:
        return
    out = Path(args.out or args.ckpt)
    save_calibration(Path(args.ckpt), out, calib)
    print(f"[calibrate] wrote {out}: dur_scale {calib['dur_scale']}"
          + (f", break_bias {calib['break_bias']}" if "break_bias" in calib else ""))
    if args.tune:
        rows = [ds.rows[int(i)] for i in np.random.default_rng(args.seed + 1).permutation(len(ds))[: args.tune_utts]]
        guidances = args.guidances if cfg.model.cfm_cond_drop > 0 else [0.0]
        scores = tune(out, rows, args.temperatures, guidances, device, args.asr)
        best = pick_setting(scores, args.tolerance, args.utmos_margin)
        calib.update({"temperature": best["temperature"], "guidance": best["guidance"],
                      "tune": {"n_utts": len(rows), "tolerance": args.tolerance,
                               "utmos_margin": args.utmos_margin, "scores": scores}})
        save_calibration(out, out, calib)
        print(f"[calibrate] sampling: temperature {best['temperature']}, guidance {best['guidance']} "
              f"(CER {best['cer']:.4f}, UTMOS {best['utmos']:.3f})")
        n_q = cfg.model.quality_bins
        if n_q > 0:
            classes = sorted({0, max(1, n_q - 1), n_q})
            qs = tune_quality(out, rows, classes, best["temperature"], best["guidance"], device, args.asr)
            pick = pick_quality(qs, args.tolerance, args.utmos_margin)
            calib.update({"quality": pick["quality"], "tune_quality": qs})
            save_calibration(out, out, calib)
            print(f"[calibrate] quality class {pick['quality']} (UTMOS {pick['utmos']:.3f}, CER {pick['cer']:.4f})")


if __name__ == "__main__":
    main()
