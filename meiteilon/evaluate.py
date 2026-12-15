"""Objective evaluation on held-out recordings.

    python -m meiteilon.evaluate --ckpt runs/E_full/best.pt --data_dir data/rasa_mni --out eval/E_full \
        --tone_model runs/tones/tone_model.pkl --max_utts 300
    python -m meiteilon.evaluate --system recording --ckpt runs/B_parser/last.pt ...   # vocoder upper bound

Modes
  tf    (default) durations come from aligning the recording (MAS), so the
        synthesis is frame-aligned with the recording and pitch, tone and
        spectrum are compared frame by frame. This isolates what the model
        predicts on top of timing.
  free  predicted durations, as in real use. Reports speaking-rate and pitch
        statistics; the saved wavs are the ones to use for listening tests.

Systems
  model      the checkpoint's synthesis (default)
  recording  the recording's own mel through the vocoder (analysis-synthesis):
             the ceiling set by the vocoder; --ckpt is still used for alignment.

Metrics (tf)
  f0_rmse_cents, f0_corr        over frames voiced in both, F0 from the audio (harvest)
  vuv_error                     share of frames whose voicing decision differs
  mcd_mel                       mel-cepstral distortion (dB) from 13 DCT coefficients of the log-mel
                                of the output audio against the recording's
  logmel_l1                     mean absolute log-mel difference (output audio vs recording)
  contour_rmse_st               rhyme contours (P points, semitones) where both are voiced
  tone_acc                      share of syllables whose synthesized pitch falls in the same
                                discovered class as the recording (needs --tone_model); spoken
                                phrases come from the pauses in the recording's alignment
Metrics (free)
  duration_ratio, f0_mean_diff_st, f0_range_ratio (std of voiced log-F0, synth / recording)
  breaks (pooled, metrics.json)  gap classes (none / short / long pause) at every space and inside-
                                sentence punctuation, synthesized durations against the recording's
                                aligned ones: class accuracy, pause precision / recall / F1, pause
                                rates and the confusion matrix. Measured on durations, so models
                                trained without phrasing are scored the same way. The recording's
                                classes come from each model's own alignment: pause_rate_ref
                                should agree across well-trained systems.
ASR (--asr, any mode; needs `pip install -e .[asr]`)
  cer, wer                      character and word error rates of a Manipuri speech recognizer's
                                transcript of the output audio against the text (meiteilon.asr),
                                pooled over all utterances in metrics.json ("asr"). Score
                                --system recording too: its rates are the floor.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .audio import MelConfig, extract_f0, f0_range, interpolate_lf0, mel_spectrogram
from .data.dataset import TTSDataset, collate, to_device
from .frontend.tokenizer import WB, Tokenizer
from .calibrate import synthesis_calibration, tuned_sampling
from .model.decoder import sampling_defaults
from .model.modules import sequence_mask
from .model.phrasing import boundary_mask, break_names, break_targets, syllable_phrase_final
from .tone.discover import is_emotional, syllable_contours
from .tone.features import SEMITONES_PER_LOG, ToneClassifier, contour_features, phrase_index
from .utils import default_device, denormalize_mel, load_model

DCT_COEFFS = 13


def mcd_from_mel(a: np.ndarray, b: np.ndarray) -> float:
    """Mel-cepstral distortion in dB between two natural-log mels [n_mels, T]."""
    from scipy.fft import dct
    ca = dct(a, type=2, norm="ortho", axis=0)[1:DCT_COEFFS + 1]
    cb = dct(b, type=2, norm="ortho", axis=0)[1:DCT_COEFFS + 1]
    return float(np.mean((10.0 / np.log(10.0)) * np.sqrt(2.0 * ((ca - cb) ** 2).sum(0))))


def f0_metrics(f0_syn: np.ndarray, f0_ref: np.ndarray) -> dict:
    T = min(len(f0_syn), len(f0_ref))
    a, b = f0_syn[:T], f0_ref[:T]
    va, vb = a > 0, b > 0
    both = va & vb
    out = {"vuv_error": float((va != vb).mean()) if T else float("nan")}
    if both.sum() >= 2:
        cents = 1200.0 * np.log2(a[both] / b[both])
        out["f0_rmse_cents"] = float(np.sqrt(np.mean(cents ** 2)))
        la, lb = np.log(a[both]), np.log(b[both])
        out["f0_corr"] = float(np.corrcoef(la, lb)[0, 1]) if la.std() > 0 and lb.std() > 0 else float("nan")
    return out


def pitch_stats(f0: np.ndarray, lf0_mean: float) -> tuple[float, float]:
    v = f0[f0 > 0]
    if len(v) < 2:
        return float("nan"), float("nan")
    st = (np.log(v) - lf0_mean) * SEMITONES_PER_LOG
    return float(st.mean()), float(st.std())


def contours_from_f0(f0: np.ndarray, starts: np.ndarray, ends: np.ndarray, n_points: int, lf0_mean: float) -> tuple:
    """Rhyme contours (semitones re speaker mean) and voiced ratios from an F0 track."""
    from .model.prosody import mean_over_spans, sample_contour
    lf0, vuv = interpolate_lf0(f0)
    st = torch.from_numpy(((lf0 - lf0_mean) * SEMITONES_PER_LOG).astype(np.float32))[None]
    s, e = torch.from_numpy(starts)[None], torch.from_numpy(ends)[None]
    c = sample_contour(st, s, e, n_points)[0].numpy()
    v = mean_over_spans(torch.from_numpy(vuv.astype(np.float32))[None], s, e)[0].numpy()
    if not vuv.any():
        v = np.zeros_like(v)
    return c, v


def break_summary(conf: np.ndarray, names: tuple[str, ...]) -> dict | None:
    """Pooled scores from a confusion matrix of gap classes (rows: recording, columns: synthesis)."""
    n = int(conf.sum())
    if n == 0:
        return None
    tp, ref_p, syn_p = int(conf[1:, 1:].sum()), int(conf[1:].sum()), int(conf[:, 1:].sum())
    prec = tp / syn_p if syn_p else float("nan")
    rec = tp / ref_p if ref_p else float("nan")
    f1 = 2 * tp / (syn_p + ref_p) if syn_p + ref_p else float("nan")  # 0 when only one side pauses
    return {"n": n, "class_acc": float(np.trace(conf) / n), "pause_precision": prec, "pause_recall": rec,
            "pause_f1": f1, "pause_rate_ref": ref_p / n, "pause_rate_syn": syn_p / n,
            "classes": list(names), "confusion_ref_by_syn": conf.tolist()}


def aggregate(rows: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r and r[k] == r[k]]  # drop NaN
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="model to evaluate (or aligner for --system recording)")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--system", choices=["model", "recording"], default="model")
    ap.add_argument("--mode", choices=["tf", "free"], default="tf")
    ap.add_argument("--max_utts", type=int, default=300)
    ap.add_argument("--tone_model", default=None, help="tone_model.pkl from meiteilon.tone.discover")
    ap.add_argument("--vocoder", default="nvidia/bigvgan_v2_24khz_100band_256x")
    ap.add_argument("--vocoder_generator", default=None)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=None,
                    help="decoder noise scale (default: the checkpoint's tuned value, else the model default)")
    ap.add_argument("--prosody_temperature", type=float, default=0.8)
    ap.add_argument("--guidance", type=float, default=None,
                    help="decoder classifier-free guidance (default: the model's, see model/decoder.py)")
    ap.add_argument("--sway", type=float, default=None, help="decoder sway sampling (default: the model's)")
    ap.add_argument("--no_calibration", action="store_true", help="ignore the checkpoint's timing calibration")
    ap.add_argument("--save_wavs", action="store_true")
    ap.add_argument("--asr", nargs="?", const="default", default=None,
                    help="also score intelligibility with the Manipuri ASR (optionally its repository or folder)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import soundfile as sf
    from .vocoder import Vocoder

    device = torch.device(args.device) if args.device else default_device()
    model, cfg, meta = load_model(args.ckpt, device)
    tok = Tokenizer(meta["tokenizer"])
    mel_cfg = MelConfig(**meta["mel"])
    frame_rate = mel_cfg.frame_rate
    voc = Vocoder(args.vocoder, args.vocoder_generator, device=device)
    clf = ToneClassifier.load(args.tone_model) if args.tone_model else None
    asr, asr_counts = None, []
    if args.asr:
        from .asr import ASR_REPO, ManipuriASR, error_counts, pooled
        asr = ManipuriASR(ASR_REPO if args.asr == "default" else args.asr)
    n_points = clf.n_points if clf else cfg.model.n_points
    use_syllables = meta["tokenizer"] == "parser" and args.mode == "tf"
    f0_method = meta.get("f0_method", "harvest")  # the tracker the training data used
    frame_ms = 1000.0 / frame_rate
    break_ms = cfg.model.break_ms
    names = break_names(len(break_ms) + 1)
    confusion = {kind: np.zeros((len(names), len(names)), dtype=np.int64) for kind in ("spaces", "punctuation")}

    ds = TTSDataset(args.data_dir, args.split, tok, meta, min_pause_frames=model.min_pause_frames)
    order = np.random.default_rng(args.seed).permutation(len(ds))
    if args.max_utts:
        order = order[: args.max_utts]
    order = sorted(order.tolist(), key=lambda i: ds.rows[i]["id"])
    out = Path(args.out)
    (out / "wavs").mkdir(parents=True, exist_ok=True)

    sampling = {**sampling_defaults(cfg.model.cfm_cond_drop), **tuned_sampling(meta)}
    sampling.update({k: v for k, v in (("temperature", args.temperature), ("guidance", args.guidance),
                                       ("sway", args.sway)) if v is not None})
    if not args.no_calibration:
        sampling.update(synthesis_calibration(meta, device))
    rows: list[dict] = []
    tone_hits = defaultdict(int)
    for n, i in enumerate(order, 1):
        r = ds.rows[i]
        item = ds[i]
        batch = to_device(collate([item]), device)
        spk_f0 = meta["f0"].get(r["speaker"], next(iter(meta["f0"].values())))
        gt_log_mel = denormalize_mel(batch["mel"][0].float(), meta)
        ref = syllable_contours(model, batch, n_points, cfg.train.mas_backend) if args.mode == "tf" else None
        if args.system == "recording":
            log_mel = gt_log_mel
        else:
            torch.manual_seed(args.seed)
            res = model.synthesize(batch["tokens"], batch["x_lengths"], batch["speaker"], batch["style"],
                                   n_syllables=batch["n_syllables"], n_steps=args.steps,
                                   prosody_temperature=args.prosody_temperature,
                                   durations=None if ref is None else ref["durations"], **sampling)
            log_mel = denormalize_mel(res["mel"][0].float(), meta)
        wav = voc(log_mel[None])[0].cpu().numpy()
        if args.save_wavs:
            sf.write(out / "wavs" / f"{r['id']}.wav", wav, mel_cfg.sample_rate)
        lo, hi = f0_range(r["speaker"])
        f0_syn = extract_f0(wav, mel_cfg, f0_floor=lo, f0_ceil=hi, method=f0_method)
        f0_ref = np.load(Path(args.data_dir) / r["f0"])
        m = {"id": r["id"], "speaker": r["speaker"], "style": r["style"], "frames_ref": int(len(f0_ref)),
             "frames_syn": int(log_mel.shape[1])}
        if asr is not None:
            hyp = asr.transcribe(wav, mel_cfg.sample_rate)
            counts = error_counts(r["text"], hyp)
            asr_counts.append(counts)
            m.update({"asr_text": hyp, "cer": counts["char_errors"] / max(1, counts["chars"]),
                      "wer": counts["word_errors"] / max(1, counts["words"])})
        if args.mode == "tf":
            m.update(f0_metrics(f0_syn, f0_ref))
            # Spectral distance of the output audio (vocoder included), so that every
            # system, the vocoded recording too, is measured the same way.
            a = mel_spectrogram(torch.from_numpy(wav), mel_cfg)[0].numpy()
            b = gt_log_mel.cpu().numpy()
            T = min(a.shape[1], b.shape[1])
            m["logmel_l1"] = float(np.abs(a[:, :T] - b[:, :T]).mean())
            m["mcd_mel"] = mcd_from_mel(a[:, :T], b[:, :T])
        else:
            mu_s, sd_s = pitch_stats(f0_syn, spk_f0["lf0_mean"])
            mu_r, sd_r = pitch_stats(f0_ref, spk_f0["lf0_mean"])
            m.update({"duration_ratio": m["frames_syn"] / max(1, m["frames_ref"]), "f0_mean_diff_st": mu_s - mu_r,
                      "f0_range_ratio": sd_s / sd_r if sd_r and sd_r == sd_r and sd_r > 0 else float("nan")})

        if args.mode == "free" and args.system == "model":
            # Gap classes at boundaries inside the utterance (the final punctuation is left out).
            tokens = batch["tokens"]
            bnd = boundary_mask(tokens, sequence_mask(batch["x_lengths"], tokens["sym"].shape[1]))
            c_ref = break_targets(model.align(batch, cfg.train.mas_backend), bnd, frame_ms, break_ms)[0].cpu().numpy()
            c_syn = break_targets(res["durations"], bnd, frame_ms, break_ms)[0].cpu().numpy()
            sym, wi = tokens["sym"][0].cpu().numpy(), tokens["word_idx"][0].cpu().numpy()
            words = np.flatnonzero(wi >= 0)
            inner = (c_ref >= 0) & (np.arange(len(sym)) < (words.max() if len(words) else 0))
            for kind, sel in (("spaces", inner & (sym == WB)), ("punctuation", inner & (sym != WB))):
                np.add.at(confusion[kind], (c_ref[sel], c_syn[sel]), 1)
            spaces = inner & (sym == WB)
            if spaces.any():
                m["pause_rate_ref"] = float((c_ref[spaces] >= 1).mean())
                m["pause_rate_syn"] = float((c_syn[spaces] >= 1).mean())

        if use_syllables and ref is not None:
            ts = tok(r["text"])
            S = ts.n_syllables
            # phrases as tone discovery measured them: punctuation plus the spaces where
            # the speaker paused (spoken), or punctuation only (text)
            if clf is None or getattr(clf, "phrases", "spoken") == "spoken":
                final = syllable_phrase_final(ts.sym, ts.role, ts.syl_idx,
                                              ref["durations"][0].float().cpu().numpy(), S, frame_ms, break_ms)
            else:
                final = np.array([s.phrase_final for s in ts.syllables], dtype=bool)
            starts = ref["starts"][0, :S].float().cpu().numpy()
            ends = ref["ends"][0, :S].float().cpu().numpy()
            c_syn, v_syn = contours_from_f0(f0_syn, starts, ends, n_points, spk_f0["lf0_mean"])
            c_ref, v_ref = contours_from_f0(f0_ref, starts, ends, n_points, spk_f0["lf0_mean"])
            ok = (v_syn >= 0.5) & (v_ref >= 0.5) & (ends - starts >= 2)
            if ok.any():
                m["contour_rmse_st"] = float(np.sqrt(np.mean((c_syn[ok] - c_ref[ok]) ** 2)))
            if clf is not None:
                phrase = phrase_index(final)
                f_syn, val_syn, _ = contour_features(c_syn, starts, ends, v_syn, phrase, frame_rate,
                                                     clf.min_voiced, clf.min_frames)
                f_ref, val_ref, _ = contour_features(c_ref, starts, ends, v_ref, phrase, frame_rate,
                                                     clf.min_voiced, clf.min_frames)
                lab_syn, _ = clf.classify(f_syn, val_syn)
                lab_ref, _ = clf.classify(f_ref, val_ref & ~final)
                both = (lab_syn >= 0) & (lab_ref >= 0)
                if both.any():
                    hits = int((lab_syn[both] == lab_ref[both]).sum())
                    m["tone_acc"] = hits / int(both.sum())
                    key = "emotional" if is_emotional(r["style"], meta) else "neutral"
                    tone_hits[f"{key}_hits"] += hits
                    tone_hits[f"{key}_n"] += int(both.sum())
        rows.append(m)
        print(f"\r{n}/{len(order)} {r['id']}", end="", flush=True)
    print()

    keys = (["f0_rmse_cents", "f0_corr", "vuv_error", "mcd_mel", "logmel_l1", "contour_rmse_st", "tone_acc"]
            if args.mode == "tf" else ["duration_ratio", "f0_mean_diff_st", "f0_range_ratio", "pause_rate_ref",
                                       "pause_rate_syn"])
    if asr is not None:
        keys = keys + ["cer", "wer"]
    summary = {"system": args.system, "mode": args.mode, "ckpt": str(args.ckpt), "split": args.split,
               "n_utts": len(rows), "vocoder": voc.source, "overall": aggregate(rows, keys),
               "by_speaker": {s: aggregate([r for r in rows if r["speaker"] == s], keys)
                              for s in sorted({r["speaker"] for r in rows})},
               "by_style": {s: aggregate([r for r in rows if r["style"] == s], keys)
                            for s in sorted({r["style"] for r in rows})}}
    if asr is not None:
        summary["asr"] = {**pooled(asr_counts), "model": asr.source}
    for key in ("neutral", "emotional"):
        if tone_hits[f"{key}_n"]:
            summary[f"tone_acc_{key}_pooled"] = tone_hits[f"{key}_hits"] / tone_hits[f"{key}_n"]
    breaks = {kind: break_summary(conf, names) for kind, conf in confusion.items() if conf.sum()}
    if breaks:
        summary["breaks"] = breaks
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("id", "speaker", "style"), k))
    with open(out / "per_utterance.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary["overall"], indent=1))
    for key in ("neutral", "emotional"):
        if f"tone_acc_{key}_pooled" in summary:
            print(f"tone accuracy ({key} styles, pooled): {summary[f'tone_acc_{key}_pooled']:.3f}")
    for kind, b in summary.get("breaks", {}).items():
        print(f"gaps at {kind} (n={b['n']}): class accuracy {b['class_acc']:.3f}, pause F1 {b['pause_f1']:.3f}, "
              f"pause rate {b['pause_rate_syn']:.2f} synthesized vs {b['pause_rate_ref']:.2f} recorded")
    print(f"wrote {out}/metrics.json and per_utterance.csv")


if __name__ == "__main__":
    main()
