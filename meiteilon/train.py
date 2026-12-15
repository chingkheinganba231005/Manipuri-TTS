"""Train MeiteiLon TTS.

    python -m meiteilon.train --config configs/B_parser.yaml \
        --set train.data_dir=/content/data/rasa_mni train.out_dir=/content/drive/MyDrive/meiteilon/B_parser

Training resumes from <out_dir>/last.pt whenever it exists, so the same command
continues a run after a Colab disconnect. `train.init_from` warm-starts a new
run from another checkpoint (matching parameters only), e.g. E from B.

last.pt is written every save_every_minutes (default 30) and every save_every
steps, and when the run is interrupted (Ctrl-C, stopping the cell, SIGTERM), so
a disconnect loses at most about half an hour. Writes are atomic: a crash during
a save leaves the previous last.pt intact. With out_dir on Google Drive the
checkpoints outlive the Colab runtime.

Files in <out_dir>:
    config.yaml        the resolved configuration
    last.pt            full state (model, EMA, optimizer, schedule, step)
    best.pt            EMA weights with the lowest validation loss
    best_asr.pt        EMA weights with the lowest character error rate of the Manipuri
                       ASR on validation sentences (train.synth_asr), checked every synth_every
    step_XXXXXXX.pt    EMA weights every save_every steps (the last keep_last)
    log.jsonl          training and validation metrics; TensorBoard logs in tb/
    samples/           mels, plots and audio of validation sentences
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import threading
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .audio import MelConfig
from .config import Config, load_config
from .data.dataset import FrameBudgetSampler, TTSDataset, collate, read_exclude, to_device
from .frontend.tokenizer import Tokenizer
from .model.decoder import sampling_defaults
from .model.phrasing import first_frame
from .data.quality import load_scores, quality_classes
from .tone.lexicon import load_tone_labels
from .utils import (EMA, build_model, default_device, denormalize_mel, inference_state, load_checkpoint,
                    lr_factor, make_meta, resolve_path, rotate_checkpoints, save_checkpoint, seed_everything,
                    warm_start)


def cpu_has_bf16() -> bool:
    """Native bfloat16 on this CPU (AMX or AVX512-BF16); emulated bf16 would be slower than fp32."""
    for name in ("_is_amx_tile_supported", "_is_avx512_bf16_supported"):
        probe = getattr(torch.cpu, name, None)
        try:
            if probe is not None and probe():
                return True
        except Exception:
            pass
    return False


def resolve_precision(requested: str, device: torch.device) -> str:
    if device.type == "cpu":
        return "bf16" if requested == "bf16" and cpu_has_bf16() else "fp32"
    if device.type != "cuda":
        return "fp32"
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        print("[train] bf16 is not supported on this GPU (e.g. T4); using fp16 with loss scaling")
        return "fp16"
    return requested


def autocast(device: torch.device, precision: str):
    if precision == "fp32" or device.type not in ("cuda", "cpu"):
        return nullcontext()
    if device.type == "cpu":
        return torch.autocast("cpu", dtype=torch.bfloat16)
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def interrupt_on_sigterm():
    """SIGTERM -> KeyboardInterrupt in this process, so a terminated run saves
    last.pt like an interrupted one. Returns a function that puts the previous
    handler back. Does nothing outside the main thread (handlers can't be set)."""
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    pid = os.getpid()

    def handler(signum, frame):
        if os.getpid() != pid:  # a forked worker: terminate as usual
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
            return
        raise KeyboardInterrupt("SIGTERM")

    prev = signal.signal(signal.SIGTERM, handler)
    return lambda: signal.signal(signal.SIGTERM, signal.SIG_DFL if prev is None else prev)


def warn_if_low_space(folder: Path, need_bytes: int) -> None:
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return
    if need_bytes and free < 2 * need_bytes:
        print(f"[train] warning: {free / 1e9:.1f} GB free where checkpoints are saved, each last.pt is "
              f"{need_bytes / 1e9:.1f} GB. On Google Drive, empty the trash (replaced checkpoints go there).")


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or n.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class Logger:
    def __init__(self, out_dir: Path):
        self.path = out_dir / "log.jsonl"
        self.tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(out_dir / "tb"))
        except Exception:  # tensorboard not installed
            pass

    def log(self, step: int, values: dict, prefix: str) -> None:
        rec = {"step": step, "kind": prefix, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in values.items()}}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if self.tb is not None:
            for k, v in values.items():
                if isinstance(v, (int, float)):
                    self.tb.add_scalar(f"{prefix}/{k}", v, step)

    def audio(self, tag: str, wav, step: int, sr: int) -> None:
        if self.tb is not None:
            self.tb.add_audio(tag, wav[None], step, sample_rate=sr)

    def flush(self) -> None:
        if self.tb is not None:
            self.tb.flush()


@torch.no_grad()
def validate(model, loader, device, precision, mas_backend, seed) -> dict:
    """Mean losses over the validation set with fixed noise, so values are comparable."""
    model.eval()
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    sums: dict[str, float] = defaultdict(float)
    n = 0
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for batch in loader:
            batch = to_device(batch, device)
            with autocast(device, precision):
                losses = model(batch, mas_backend=mas_backend)
            B = len(batch["ids"])
            for k, v in losses.items():
                if not k.startswith("_"):
                    sums[k] += float(v) * B
            n += B
    return {k: v / max(n, 1) for k, v in sums.items()}


def pick_sample_indices(rows: list[dict], n: int) -> list[int]:
    """Up to n validation sentences of medium length covering speakers and styles."""
    by_key: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if 2.0 <= r["duration"] <= 8.0:
            by_key[(r["speaker"], r["style"])].append(i)
    styles = sorted({k[1] for k in by_key})
    # every speaker in one style, then the next style
    keys = sorted(by_key, key=lambda k: (styles.index(k[1]), k[0]))
    picked = [by_key[k][0] for k in keys][:n]
    return picked or list(range(min(n, len(rows))))


class SampleWriter:
    def __init__(self, cfg: Config, meta: dict, out_dir: Path, device: torch.device):
        self.cfg, self.meta, self.out_dir, self.device = cfg, meta, out_dir / "samples", device
        self.vocoder = None
        self._vocoder_failed = cfg.train.synth_vocoder in ("", "none", None)
        self.asr = None
        self._asr_failed = not cfg.train.synth_asr

    def _get_vocoder(self):
        if self.vocoder is None and not self._vocoder_failed:
            try:
                from .vocoder import Vocoder
                self.vocoder = Vocoder(self.cfg.train.synth_vocoder, device=self.device)
            except Exception as e:  # no network, no weights...: keep training, write mels only
                print(f"[train] vocoder unavailable ({type(e).__name__}: {e}); samples will be mels only")
                self._vocoder_failed = True
        return self.vocoder

    def _get_asr(self):
        if self.asr is None and not self._asr_failed:
            try:
                from .asr import ManipuriASR
                self.asr = ManipuriASR(threads=2)
            except Exception as e:  # onnx-asr not installed, no network...: keep training without it
                print(f"[train] ASR unavailable ({type(e).__name__}: {e}); no intelligibility scores")
                self._asr_failed = True
        return self.asr

    @torch.no_grad()
    def intelligibility(self, model, dataset: TTSDataset, indices: list[int]) -> dict | None:
        """Pooled CER and WER of the ASR's transcripts of these sentences, synthesized
        as in use (predicted durations, fixed noise); None without ASR or vocoder."""
        asr = self._get_asr()
        voc = self._get_vocoder() if asr is not None else None
        if asr is None or voc is None:
            return None
        from .asr import error_counts, pooled
        counts = []
        for i in indices:
            batch = to_device(collate([dataset[i]]), self.device)
            torch.manual_seed(1234)
            res = model.synthesize(batch["tokens"], batch["x_lengths"], batch["speaker"], batch["style"],
                                   n_syllables=batch["n_syllables"], **sampling_defaults(model.cfg.cfm_cond_drop))
            wav = voc(denormalize_mel(res["mel"][0].float(), self.meta)[None])[0].cpu().numpy()
            counts.append(error_counts(dataset.rows[i]["text"], asr.transcribe(wav, voc.sample_rate)))
        return pooled(counts)

    @torch.no_grad()
    def write(self, model, dataset: TTSDataset, indices: list[int], step: int, logger: Logger) -> None:
        import numpy as np
        import soundfile as sf
        out = self.out_dir / f"step_{step:07d}"
        out.mkdir(parents=True, exist_ok=True)
        voc = self._get_vocoder()
        for i in indices:
            item = dataset[i]
            batch = to_device(collate([item]), self.device)
            torch.manual_seed(1234)
            res = model.synthesize(batch["tokens"], batch["x_lengths"], batch["speaker"], batch["style"],
                                   n_syllables=batch["n_syllables"], **sampling_defaults(model.cfg.cfm_cond_drop))
            mel = denormalize_mel(res["mel"][0].float(), self.meta)
            np.save(out / f"{item['id']}.npy", mel.cpu().numpy().astype(np.float32))
            gt = denormalize_mel(item["mel"].to(self.device), self.meta)
            lf0 = res.get("lf0_frames")
            _plot(out / f"{item['id']}.png", gt.cpu().numpy(), mel.cpu().numpy(),
                  item["lf0"].numpy(), None if lf0 is None else lf0[0].float().cpu().numpy(),
                  title=f"{item['id']}  step {step}")
            if voc is not None:
                wav = voc(mel[None])[0].cpu().numpy()
                sf.write(out / f"{item['id']}.wav", wav, voc.sample_rate)
                logger.audio(f"sample/{item['id']}", wav, step, voc.sample_rate)


def _plot(path: Path, gt, gen, lf0_gt, lf0_gen, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(3, 1, figsize=(12, 8))
    ax[0].imshow(gt, origin="lower", aspect="auto", interpolation="none")
    ax[0].set_title("recording")
    ax[1].imshow(gen, origin="lower", aspect="auto", interpolation="none")
    ax[1].set_title("synthesized (free running: predicted durations)")
    ax[2].plot(lf0_gt, label="recording log-F0 (speaker-normalized)", alpha=0.7)
    if lf0_gen is not None:
        ax[2].plot(lf0_gen, label="predicted contour", alpha=0.7)
    ax[2].legend(loc="upper right")
    ax[2].set_xlabel("frame (recording and synthesis have different lengths)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)



def quality_labels(data_dir, n_bins: int, meta: dict) -> dict[str, int]:
    """Quality class of every scored utterance (classes from the training split's residual quantiles),
    for a model with model.quality_bins > 0; the edges go into meta["quality"]."""
    if n_bins <= 0:
        return {}
    from .data.dataset import read_manifest
    scores = load_scores(data_dir)
    if not scores:
        print(f"[train] warning: model.quality_bins = {n_bins} but {data_dir}/quality.json is missing "
              "(python -m meiteilon.data.quality): every utterance gets the class 'unknown'")
        meta["quality"] = {"bins": n_bins, "scored": 0}
        return {}
    root = Path(data_dir)
    train_rows = read_manifest(root / "train.jsonl")
    labels, edges = quality_classes(train_rows, scores, n_bins)
    for split in ("val", "test"):
        if (root / f"{split}.jsonl").exists():
            labels.update(quality_classes(read_manifest(root / f"{split}.jsonl"), scores, n_bins, edges)[0])
    meta["quality"] = {"bins": n_bins, "edges": edges, "scored": len(labels), "measure": "UTMOS residual"}
    print(f"[train] quality classes: {len(labels)} utterances scored, {n_bins} classes (edges {[round(e, 3) for e in edges]})")
    return labels

def train(cfg: Config, device: str | None = None) -> Path:
    tc, mc = cfg.train, cfg.model
    out = Path(tc.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(tc.seed)
    dev = torch.device(device) if device else default_device()
    precision = resolve_precision(tc.precision, dev)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    stats = json.loads((Path(tc.data_dir) / "stats.json").read_text(encoding="utf-8"))
    tok = Tokenizer(mc.tokenizer)
    meta = make_meta(stats, tok, MelConfig())
    tc.tone_labels, mc.text_bert = resolve_path(tc.tone_labels), resolve_path(mc.text_bert)
    tone_labels = load_tone_labels(tc.tone_labels)
    if mc.n_tones and not tone_labels:
        print("[train] warning: n_tones > 0 but no tone_labels: the tone head gets no supervision")
    if tone_labels and not mc.n_tones:
        print("[train] note: tone labels given but n_tones = 0; they are ignored")
    if tone_labels and mc.n_tones:
        names = json.loads(Path(tc.tone_labels).read_text(encoding="utf-8")).get("names")
        if names:
            meta["tone_names"] = list(names)  # shown by synthesize --explain

    frame_ms = 1000.0 * meta["mel"]["hop_length"] / meta["mel"]["sample_rate"]
    min_pause = first_frame(float(mc.break_ms[0]), frame_ms)  # silences this long are pauses
    tc.exclude = resolve_path(tc.exclude)
    exclude = read_exclude(tc.exclude)
    quality = quality_labels(tc.data_dir, mc.quality_bins, meta)
    train_set = TTSDataset(tc.data_dir, "train", tok, stats, tone_labels, min_pause_frames=min_pause, exclude=exclude,
                           quality=quality)
    val_set = TTSDataset(tc.data_dir, "val", tok, stats, tone_labels, min_pause_frames=min_pause, exclude=exclude,
                         quality=quality)
    if exclude:
        print(f"[train] {tc.exclude}: {len(exclude)} utterances left out; train {len(train_set)}, val {len(val_set)}")
    if len(train_set) == 0 or len(val_set) == 0:
        raise SystemExit(f"[train] empty split in {tc.data_dir}: train {len(train_set)}, val {len(val_set)} "
                         "utterances; prepare more data or raise --val_frac")
    sampler = FrameBudgetSampler(train_set.lengths(), tc.max_frames_per_batch, shuffle=True, seed=tc.seed)
    val_sampler = FrameBudgetSampler(val_set.lengths(), tc.max_frames_per_batch, shuffle=False)
    pin = dev.type == "cuda"
    loader = DataLoader(train_set, batch_sampler=sampler, collate_fn=collate, num_workers=tc.num_workers,
                        pin_memory=pin, persistent_workers=tc.num_workers > 0)
    val_loader = DataLoader(val_set, batch_sampler=val_sampler, collate_fn=collate,
                            num_workers=min(2, tc.num_workers), pin_memory=pin)

    if mc.text_bert and not mc.text_bert_arch:
        bert_ck = torch.load(mc.text_bert, map_location="cpu", weights_only=False)
        mc.text_bert_arch = dict(bert_ck["arch"])
        meta["text_bert"] = {"file": Path(mc.text_bert).name, "step": bert_ck.get("step"),
                             "eval": bert_ck.get("eval"), "corpus": bert_ck.get("corpus")}
        print(f"[train] frozen text BERT from {mc.text_bert} (step {bert_ck.get('step')})")
    model = build_model(cfg, meta).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    opt = torch.optim.AdamW(param_groups(model, tc.weight_decay), lr=tc.lr, betas=(0.9, 0.99), eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, tc.warmup_steps, tc.max_steps, tc.min_lr_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    step, epoch, best, best_cer = 0, 0, math.inf, math.inf

    last = out / "last.pt"
    if last.exists():
        ck = load_checkpoint(last, map_location="cpu")
        model.load_state_dict(ck["model"])
        ema = EMA(model, tc.ema_decay)
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, epoch, best = ck["step"], ck["epoch"], ck.get("best", math.inf)
        best_cer = ck.get("best_cer", math.inf)
        seed_everything(tc.seed + step)
        print(f"[train] resumed from {last} at step {step}")
    else:
        if tc.init_from:
            info = warm_start(model, tc.init_from)
            src = info["source_meta"]
            for key in ("tokenizer", "speakers", "styles"):
                if src.get(key) is not None and src.get(key) != meta.get(key):
                    print(f"[train] warning: init_from checkpoint has different {key}: {src.get(key)} vs {meta.get(key)}")
            print(f"[train] warm start from {tc.init_from}: {info['loaded']}/{info['total']} tensors; "
                  f"new: {len(info['new'])}; shape mismatch: {info['shape_mismatch'][:8]}")
        ema = EMA(model, tc.ema_decay)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True))

    logger = Logger(out)
    samples = SampleWriter(cfg, meta, out, dev)
    sample_idx = pick_sample_indices(val_set.rows, tc.n_synth)
    asr_idx = pick_sample_indices(val_set.rows, tc.n_asr)
    print(f"[train] {n_params / 1e6:.1f}M trainable"
          + (f" + {n_frozen / 1e6:.1f}M frozen" if n_frozen else "") + f" parameters | device {dev} | precision {precision} | "
          f"train {len(train_set)} utts / {len(sampler)} batches | val {len(val_set)} utts")

    t_saved, snapshot_step = time.time(), -1

    def save(snapshot: bool = True, must: bool = False) -> bool:
        """last.pt (full state) and, with snapshot, step_XXXXXXX.pt (EMA weights).
        A failed write (e.g. a full Drive) is reported and training goes on,
        unless must is set. Returns whether the files were written."""
        nonlocal t_saved, snapshot_step
        state = {"format": "meiteilon-tts-1", "model": model.state_dict(), "ema": ema.state_dict(),
                 "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                 "step": step, "epoch": epoch, "best": best, "best_cer": best_cer, "config": cfg.to_dict(),
                 "meta": meta}
        warn_if_low_space(out, last.stat().st_size if last.exists() else 0)
        try:
            save_checkpoint(last, state)
            if snapshot:
                save_checkpoint(out / f"step_{step:07d}.pt",
                                inference_state(ema.state_dict(), cfg.to_dict(), meta, step))
                rotate_checkpoints(out, tc.keep_last)
                snapshot_step = step
            return True
        except OSError as e:
            if must:
                raise
            print(f"[train] could not save at step {step}: {e}\n[train] training goes on, but until a save "
                  "succeeds a disconnect loses the work since the last one: free some space", flush=True)
            return False
        finally:
            t_saved = time.time()

    model.train()
    acc: dict[str, float] = defaultdict(float)
    n_acc, frames_acc, bad_steps = 0, 0, 0
    t_log = time.time()
    restore_sigterm = interrupt_on_sigterm()
    try:
        while step < tc.max_steps:
            sampler.set_epoch(epoch)
            for batch in loader:
                batch = to_device(batch, dev)
                with autocast(dev, precision):
                    losses = model(batch, mas_backend=tc.mas_backend)
                loss = losses["total"]
                if not torch.isfinite(loss):
                    bad_steps += 1
                    print(f"[train] non-finite loss at step {step} ({bad_steps} so far); batch skipped: "
                          + ", ".join(f"{k}={float(v):.3g}" for k, v in losses.items() if not k.startswith("_")))
                    opt.zero_grad(set_to_none=True)
                    if bad_steps > 50:
                        raise RuntimeError("too many non-finite losses; lower the learning rate or use fp32")
                    continue
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                ema.update(model, step)
                step += 1

                for k, v in losses.items():
                    if not k.startswith("_"):
                        acc[k] += float(v.detach())
                acc["grad_norm"] += float(gnorm)
                n_acc += 1
                frames_acc += int(batch["y_lengths"].sum())

                if step % tc.log_every == 0:
                    dt = time.time() - t_log
                    vals = {k: v / n_acc for k, v in acc.items()}
                    vals.update({"lr": sched.get_last_lr()[0], "epoch": epoch,
                                 "audio_sec_per_sec": frames_acc / MelConfig().frame_rate / max(dt, 1e-6)})
                    logger.log(step, vals, "train")
                    print(f"step {step:>7} ep {epoch:>3} | " + " ".join(
                        f"{k} {v:.4f}" for k, v in vals.items() if k not in ("epoch",)), flush=True)
                    acc.clear()
                    n_acc, frames_acc, t_log = 0, 0, time.time()

                if step % tc.val_every == 0:
                    vals = validate(ema.model, val_loader, dev, precision, tc.mas_backend, tc.seed)
                    logger.log(step, vals, "val")
                    print(f"[val] step {step} | " + " ".join(f"{k} {v:.4f}" for k, v in vals.items()), flush=True)
                    if vals["total"] < best:
                        best = vals["total"]
                        try:
                            save_checkpoint(out / "best.pt",
                                            inference_state(ema.state_dict(), cfg.to_dict(), meta, step))
                        except OSError as e:
                            print(f"[train] could not save best.pt: {e}", flush=True)

                if step % tc.save_every == 0:
                    save()
                elif tc.save_every_minutes > 0 and time.time() - t_saved >= 60 * tc.save_every_minutes:
                    if save(snapshot=False):
                        print(f"[train] saved last.pt at step {step}", flush=True)

                if tc.synth_every and step % tc.synth_every == 0:
                    samples.write(ema.model, val_set, sample_idx, step, logger)
                    scores = samples.intelligibility(ema.model, val_set, asr_idx)
                    if scores is not None:
                        logger.log(step, {"cer": scores["cer"], "wer": scores["wer"]}, "asr")
                        print(f"[asr] step {step} | CER {scores['cer']:.4f} WER {scores['wer']:.4f} "
                              f"({scores['n_utts']} validation sentences)", flush=True)
                        if scores["cer"] < best_cer:
                            best_cer = scores["cer"]
                            try:
                                save_checkpoint(out / "best_asr.pt",
                                                inference_state(ema.state_dict(), cfg.to_dict(), meta, step))
                            except OSError as e:
                                print(f"[train] could not save best_asr.pt: {e}", flush=True)
                    logger.flush()

                if step >= tc.max_steps:
                    break
            epoch += 1
    except KeyboardInterrupt:
        print(f"[train] interrupted at step {step}; saving last.pt", flush=True)
        save(snapshot=False, must=True)
        print("[train] saved; run the same command again to continue", flush=True)
        raise
    finally:
        restore_sigterm()
    if snapshot_step != step:  # not saved at this very step already
        save(must=True)
    logger.flush()
    print(f"[train] finished at step {step}; checkpoints in {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=[], help="YAML config file(s)")
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE", help="config overrides")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    train(load_config(args.config, args.set), args.device)


if __name__ == "__main__":
    main()
