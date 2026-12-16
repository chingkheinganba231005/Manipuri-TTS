"""Refit the pause head and the syllable pitch head of a trained checkpoint, stopping each where its
validation loss is lowest.

    python scripts/refit_heads.py --ckpt runs/final/best_asr.pt --data_dir data/rasa_mni \
        --out runs/final/refit.pt
    python -m meiteilon.calibrate --ckpt runs/final/refit.pt --data_dir data/rasa_mni --tune

Why. Two small parts of the model predict, from text alone, what the recording would have done:

* the break head: whether each word gap gets a pause, and how long;
* the syllable prosody module: each syllable's pitch contour, and its tone class.

Over the 150k-step run both memorized the training recordings. Their training losses kept falling
while their validation losses rose: the break head's from 0.648 (step 10k) to 1.101, the pitch
contour's from 0.644 (step 14k) to 0.952, the tone head's from 0.018 (step 36k) to 0.031. The
decoder kept improving to the end (validation flow loss 0.229 at step 150k), and the speech
recognizer's error rate was lowest at step 50k, where the heads had already drifted (break 0.789,
pitch 0.738).

What it does. The trained model computes, once, each head's inputs from the training and validation
recordings, with the recording's own alignment and pauses, as in training: the encoder states and
the speaker and style condition for the break head; the phrase-aware states pooled per syllable,
the recorded pitch contour of every syllable and its tone label for the prosody module. Each head is
then trained on these alone, twice: on from its current weights at a low learning rate, and from a
fresh start at a higher one, both with stronger dropout and weight decay. Validation loss is
measured after every epoch (with the same noise each time, so epochs compare fairly), and the best
epoch of either run is kept. A head is replaced only if that beats the head it started from by
--min_gain. Nothing else in the model changes: the break head reads the encoder's states
detached, and the prosody module's output goes to the decoder only as a pitch contour, the kind of
contour the decoder was trained on.

The written checkpoint holds averaged weights only, and no calibration: run
`python -m meiteilon.calibrate --tune` on it (the pause-rate matching depends on the break head).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meiteilon.data.dataset import FrameBudgetSampler, TTSDataset, collate, to_device  # noqa: E402
from meiteilon.frontend.tokenizer import Tokenizer  # noqa: E402
from meiteilon.model.modules import sequence_mask  # noqa: E402
from meiteilon.model.phrasing import boundary_mask, break_targets  # noqa: E402
from meiteilon.model.prosody import pool_tokens  # noqa: E402
from meiteilon.utils import default_device, inference_state, load_checkpoint, load_model, save_checkpoint  # noqa: E402

HEADS = {"break": "breaks", "prosody": "prosody"}     # name on the command line -> attribute of the model


# --- cached inputs ---------------------------------------------------------------------------------
@torch.no_grad()
def capture(model, dataset, device, heads: list[str], max_utts: int | None = None, max_frames: int = 30000,
            seed: int = 0) -> dict[str, list[dict]]:
    """Per utterance and head, the head's inputs and targets (states in half precision, on the CPU).

    break:   h [N, d] encoder states, g [d] condition, brk [N] the aligned gap class, bnd [N] the gap mask
    prosody: a, ar [S, d] phrase-aware states pooled over each syllable and over its rhyme, g [d],
             mask [S] the syllable mask, target [S, P] the recorded rhyme contour, valid [S],
             tone [S] (-1 where unlabelled)"""
    lengths = dataset.lengths()
    if max_utts and max_utts < len(dataset):
        keep = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:max_utts].tolist()
        dataset, lengths = torch.utils.data.Subset(dataset, keep), [lengths[i] for i in keep]
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=FrameBudgetSampler(lengths, max_frames, shuffle=False),
                                         collate_fn=collate, num_workers=0)
    out: dict[str, list[dict]] = {k: [] for k in heads}
    for batch in loader:
        b = to_device(batch, device)
        tok = b["tokens"]
        x_mask = sequence_mask(b["x_lengths"], tok["sym"].shape[1])
        durations = model.align(b, "auto").float()
        g = model.global_cond(b["speaker"], b["style"])
        h, _ = model.encoder(tok, x_mask, g)
        e = 0.0
        if model.breaks is not None:
            bnd = boundary_mask(tok, x_mask)
            brk = break_targets(durations, bnd, model.frame_ms, model.cfg.break_ms)
            e = model.phrase(tok, x_mask, bnd, brk)
        if "prosody" in heads:
            pt = model._prosody_targets(b, durations, x_mask)
            hp = h + e
            a, ar = pool_tokens(hp, pt["assign"]), pool_tokens(hp, pt["assign_rhyme"])
            tone = b.get("tone")
            tone = tone[:, :pt["S"]] if tone is not None else None
        for i in range(h.shape[0]):
            if "break" in heads:
                n = int(b["x_lengths"][i])
                out["break"].append({"h": h[i, :n].half().cpu(), "g": g[i].half().cpu(),
                                     "brk": brk[i, :n].cpu(), "bnd": bnd[i, :n].cpu()})
            if "prosody" in heads:
                s = max(int(b["n_syllables"][i]), 1)
                out["prosody"].append({"a": a[i, :s].half().cpu(), "ar": ar[i, :s].half().cpu(),
                                       "g": g[i].half().cpu(), "mask": pt["syl_mask"][i, :s].cpu(),
                                       "target": pt["target"][i, :s].float().cpu(),
                                       "valid": pt["valid"][i, :s].cpu(),
                                       "tone": (tone[i, :s].cpu() if tone is not None
                                                else torch.full((s,), -1, dtype=torch.long))})
    return out


# --- losses on cached inputs -------------------------------------------------------------------------
def break_batch(head, items: list[dict], device, smoothing: float = 0.0) -> tuple[torch.Tensor, dict]:
    n = max(it["h"].shape[0] for it in items)
    B, d = len(items), items[0]["h"].shape[1]
    h = torch.zeros(B, n, d)
    mask = torch.zeros(B, n, dtype=torch.bool)
    brk = torch.zeros(B, n, dtype=torch.long)
    bnd = torch.zeros(B, n, dtype=torch.bool)
    for i, it in enumerate(items):
        k = it["h"].shape[0]
        h[i, :k], mask[i, :k], brk[i, :k], bnd[i, :k] = it["h"].float(), True, it["brk"], it["bnd"]
    g = torch.stack([it["g"].float() for it in items])
    h, mask, g, brk, bnd = (t.to(device) for t in (h, mask, g, brk, bnd))
    gaps = int(bnd.sum())
    if gaps == 0:
        return h.sum() * 0.0, {"break": (0.0, 0), "break_acc": (0.0, 0)}
    logits = head(h, mask, g)[bnd].float()
    loss = F.cross_entropy(logits, brk[bnd], label_smoothing=smoothing)
    with torch.no_grad():
        plain = float(F.cross_entropy(logits, brk[bnd]))
        acc = float((logits.argmax(-1) == brk[bnd]).float().mean())
    return loss, {"break": (plain, gaps), "break_acc": (acc, gaps)}


def prosody_batch(mod, items: list[dict], device, w_prosody: float = 1.0, w_tone: float = 1.0
                  ) -> tuple[torch.Tensor, dict]:
    """The prosody module's own training loss, on syllable states pooled in advance: the pooled states
    of a batch are laid side by side and an identity assignment pools them again, unchanged."""
    S = max(it["a"].shape[0] for it in items)
    B, d = len(items), items[0]["a"].shape[1]
    P = items[0]["target"].shape[1]
    h = torch.zeros(B, 2 * S, d)
    assign = torch.zeros(B, S, 2 * S)
    assign_r = torch.zeros(B, S, 2 * S)
    syl_mask = torch.zeros(B, S, dtype=torch.bool)
    target = torch.zeros(B, S, P)
    valid = torch.zeros(B, S, dtype=torch.bool)
    tone = torch.full((B, S), -1, dtype=torch.long)
    eye = torch.eye(S)
    for i, it in enumerate(items):
        s = it["a"].shape[0]
        h[i, :s], h[i, S:S + s] = it["a"].float(), it["ar"].float()
        assign[i, :s, :S] = eye[:s]
        assign_r[i, :s, S:] = eye[:s]
        syl_mask[i, :s], target[i, :s], valid[i, :s], tone[i, :s] = it["mask"], it["target"], it["valid"], it["tone"]
    g = torch.stack([it["g"].float() for it in items])
    args = [t.to(device) for t in (h, g, assign, assign_r, syl_mask, target, valid, tone)]
    has_tone = getattr(mod, "n_tones", 0) > 0 and bool((tone >= 0).any())
    losses = mod(*args[:7], args[7] if has_tone else None)
    n_valid = int((valid & syl_mask).sum())
    n_tone = int(((tone >= 0) & syl_mask).sum())
    loss = w_prosody * losses["prosody"] + (w_tone * losses["tone"] if "tone" in losses else 0.0)
    stats = {"prosody": (float(losses["prosody"].detach()), n_valid)}
    if "tone" in losses:
        stats["tone"] = (float(losses["tone"].detach()), n_tone)
    return loss, stats


def evaluate(fn, mod, items: list[dict], device, batch: int, weights: dict[str, float], seed: int = 1234) -> dict:
    """Weighted means of the batch statistics; `score` is the weighted sum of the losses that are trained.
    The noise of the flow loss is drawn from the same seed every time."""
    mod.eval()
    torch.manual_seed(seed)
    tot: dict[str, list[float]] = {}
    with torch.no_grad():
        for s in range(0, len(items), batch):
            _, stats = fn(mod, items[s:s + batch], device)
            for k, (v, n) in stats.items():
                acc = tot.setdefault(k, [0.0, 0])
                acc[0] += v * n
                acc[1] += n
    out = {k: v / max(n, 1) for k, (v, n) in tot.items()}
    out["score"] = sum(w * out.get(k, 0.0) for k, w in weights.items())
    return out


def set_dropout(mod, p: float) -> None:
    for m in mod.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = p


def reinit(mod) -> None:
    for m in mod.modules():
        if m is not mod and hasattr(m, "reset_parameters"):
            m.reset_parameters()


def train_head(fn, mod, train: list[dict], val: list[dict], device, weights: dict[str, float], lr: float,
               epochs: int, patience: int, weight_decay: float, batch: int, seed: int, label: str, log=print
               ) -> tuple[dict, dict]:
    """Train `mod` with `fn`'s loss; returns (state of the best validation epoch, its scores)."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    best_state, best, stale = copy.deepcopy(mod.state_dict()), None, 0
    for ep in range(1, epochs + 1):
        mod.train()
        order = torch.randperm(len(train), generator=gen).tolist()
        run, cnt = 0.0, 0
        for s in range(0, len(order), batch):
            loss, _ = fn(mod, [train[i] for i in order[s:s + batch]], device, train=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            run, cnt = run + float(loss.detach()), cnt + 1
        cur = evaluate(fn, mod, val, device, batch, weights)
        mark = ""
        if best is None or cur["score"] < best["score"] - 1e-4:
            best_state, best, stale, mark = copy.deepcopy(mod.state_dict()), dict(cur, epoch=ep), 0, "  best"
        else:
            stale += 1
        log(f"[refit] {label} epoch {ep:2d}: train {run / max(cnt, 1):.4f}  validation "
            + "  ".join(f"{k} {v:.4f}" for k, v in cur.items()) + mark)
        if stale >= patience:
            break
    return best_state, best


def refit(name: str, mod, train: list[dict], val: list[dict], device, cfg, args, log=print) -> dict:
    """Both runs (continued and fresh) for one head; loads the best weights into `mod` and returns a report."""
    if name == "break":
        weights = {"break": 1.0}

        def fn(m, items, dev, train=False):
            return break_batch(m, items, dev, args.smoothing if train else 0.0)
    else:
        weights = {"prosody": cfg.w_prosody, "tone": cfg.w_tone}

        def fn(m, items, dev, train=False):
            return prosody_batch(m, items, dev, cfg.w_prosody, cfg.w_tone)
    mod.to(device)
    start_state = copy.deepcopy(mod.state_dict())
    start = evaluate(fn, mod, val, device, args.batch, weights)
    log(f"[refit] {name} as trained: " + "  ".join(f"{k} {v:.4f}" for k, v in start.items()))
    report = {"start": start, "runs": {}}
    best_state, best = start_state, dict(start, epoch=0, run="as trained")
    for run, lr in (("continued", args.lr), ("fresh", args.lr_fresh)):
        mod.load_state_dict(start_state)
        if run == "fresh":
            reinit(mod)
        set_dropout(mod, args.dropout)
        state, scores = train_head(fn, mod, train, val, device, weights, lr, args.epochs, args.patience,
                                   args.weight_decay, args.batch, args.seed, f"{name} {run}", log)
        report["runs"][run] = scores
        if scores["score"] < best["score"]:
            best_state, best = state, dict(scores, run=run)
    gain = start["score"] - best["score"]
    report.update({"best": best, "gain": gain, "replaced": best["run"] != "as trained" and gain >= args.min_gain})
    mod.load_state_dict(best_state if report["replaced"] else start_state)
    set_dropout(mod, cfg.dropout)
    log(f"[refit] {name}: best {best['run']} (validation {best['score']:.4f}, as trained {start['score']:.4f}, "
        f"gain {gain:.4f}) -> " + ("replaced" if report["replaced"] else "kept as trained"))
    return report


def write_checkpoint(src: Path, out: Path, model, heads: list[str], report: dict) -> None:
    """src's averaged weights with the refitted heads' replaced; no optimizer state, no calibration."""
    ck = load_checkpoint(src)
    ema = dict(ck["ema"] if ck.get("ema") is not None else ck["model"])
    for name in heads:
        attr = HEADS[name]
        for k, v in getattr(model, attr).state_dict().items():
            key = f"{attr}.{k}"
            assert key in ema, f"{key} is not in {src}"
            ema[key] = v.detach().cpu().to(ema[key].dtype)
    meta = {k: v for k, v in ck["meta"].items() if k != "calibration"}
    meta["refit"] = report
    save_checkpoint(out, inference_state(ema, ck["config"], meta, ck.get("step", 0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads", nargs="+", default=["break", "prosody"], choices=list(HEADS))
    ap.add_argument("--max_train", type=int, default=None, help="use at most this many training recordings")
    ap.add_argument("--max_val", type=int, default=None, help="use at most this many validation recordings")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4, help="continuing from the trained weights")
    ap.add_argument("--lr_fresh", type=float, default=5e-4, help="training from a fresh start")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--smoothing", type=float, default=0.05, help="label smoothing of the break classes")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--min_gain", type=float, default=0.01, help="replace a head only if its validation loss falls by this much")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else default_device()
    model, cfg, meta = load_model(args.ckpt, device)
    model.eval()
    heads = [h for h in args.heads if getattr(model, HEADS[h], None) is not None]
    if not heads:
        raise SystemExit(f"the model has none of {args.heads}")
    tok = Tokenizer(meta["tokenizer"])
    sets = {s: TTSDataset(args.data_dir, s, tok, meta, min_pause_frames=model.min_pause_frames) for s in ("train", "val")}
    print(f"[refit] heads {heads}; caching their inputs from {min(len(sets['train']), args.max_train or 10**9)} "
          f"training and {min(len(sets['val']), args.max_val or 10**9)} validation recordings", flush=True)
    train = capture(model, sets["train"], device, heads, args.max_train, seed=args.seed)
    val = capture(model, sets["val"], device, heads, args.max_val, seed=args.seed)
    for p in model.parameters():
        p.requires_grad_(False)
    report = {}
    for name in heads:
        mod = getattr(model, HEADS[name])
        for p in mod.parameters():
            p.requires_grad_(True)
        report[name] = refit(name, mod, train[name], val[name], device, cfg.model, args,
                             log=lambda s: print(s, flush=True))
        for p in mod.parameters():
            p.requires_grad_(False)
    print(json.dumps({k: {"start": v["start"], "best": v["best"], "gain": v["gain"], "replaced": v["replaced"]}
                      for k, v in report.items()}, indent=1))
    if not any(v["replaced"] for v in report.values()):
        print("[refit] no head improved by --min_gain: nothing written")
        return
    write_checkpoint(Path(args.ckpt), Path(args.out), model, heads, report)
    print(f"[refit] wrote {args.out}; now run python -m meiteilon.calibrate --tune on it "
          "(the calibration is not carried over)")


if __name__ == "__main__":
    main()
