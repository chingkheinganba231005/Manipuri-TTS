"""Pretrain MeiteiLon-BERT on Meitei Mayek text (see meiteilon/model/text_bert.py).

    python -m meiteilon.text_pretrain --text wiki.txt --manifest data/train.jsonl \
        --exclude data/val.jsonl data/test.jsonl --out runs/bert

Text is split into sentences, sentences of one paragraph are packed into chunks
of at most --max_tokens parser tokens, and a chunk whose normalized text matches
an utterance of an --exclude manifest is dropped, so that the TTS evaluation
never sees its sentences, not even as text.

Objectives (PL-BERT): 15% of the words are picked; their tokens become [MASK]
(80%), a random sound (10%) or stay (10%), and their symbols are predicted.
The vowel of every syllable also predicts which word it belongs to, out of the
--n_words most frequent words (one prediction per syllable keeps the large word
softmax cheap on a CPU).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .frontend.normalize import normalize_text
from .frontend.tokenizer import PARSER_SYMBOLS, R_NUCLEUS, ROLES, SPECIALS, UNK, Tokenizer
from .model.text_bert import DEFAULT_ARCH, SyllableBERT

KEYS = ("sym", "role", "sylpos", "tone_mark", "word_idx")
_SENT_END = re.compile(r"(?<=[꯫?!।꫱])\s+")
IGNORE = -100


def split_sentences(line: str) -> list[str]:
    return [s.strip() for s in _SENT_END.split(line.strip()) if s.strip()]


def read_lines(paths: list[str], manifests: list[str]) -> list[str]:
    lines = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            lines += [ln.strip() for ln in fh if ln.strip()]
    for p in manifests:
        with open(p, encoding="utf-8") as fh:
            lines += [json.loads(ln)["text"] for ln in fh if ln.strip()]
    return lines


def excluded_texts(manifests: list[str]) -> set[str]:
    out = set()
    for p in manifests:
        with open(p, encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    out.add(" ".join(normalize_text(json.loads(ln)["text"]).words))
    return out


def build_corpus(lines: list[str], exclude: set[str], max_tokens: int, min_words: int, max_unk: float,
                 window_words: int = 30) -> tuple[list[dict], Counter, Counter]:
    """-> chunks (token arrays + their words), word counts, drop reasons."""
    tok = Tokenizer("parser")
    drops: Counter = Counter()
    pieces: list[tuple[int, str, int]] = []           # (line index, text, n_tokens)
    for li, line in enumerate(lines):
        for sent in split_sentences(line):
            norm = normalize_text(sent)
            words = norm.words
            if len(words) < min_words:
                drops["short"] += 1
                continue
            if " ".join(words) in exclude:
                drops["excluded"] += 1
                continue
            parts = [sent] if len(words) <= window_words else \
                [" ".join(words[i:i + window_words]) for i in range(0, len(words), window_words)]
            for part in parts:
                ts = tok(part)
                n = len(ts)
                if n > max_tokens:
                    drops["long"] += 1
                    continue
                if (ts.sym == UNK).mean() > max_unk:
                    drops["unknown"] += 1
                    continue
                pieces.append((li, part, n))
    chunks, counts = [], Counter()
    i = 0
    while i < len(pieces):
        li, text, n = pieces[i]
        j = i + 1
        while j < len(pieces) and pieces[j][0] == li and n + pieces[j][2] - 1 <= max_tokens:
            text, n = text + " " + pieces[j][1], n + pieces[j][2] - 1
            j += 1
        ts = tok(text)
        if len(ts) > max_tokens:                        # packing estimate was off: keep the first piece alone
            ts, j = tok(pieces[i][1]), i + 1
        counts.update(ts.words)
        # Compact storage (small ints, words as one string): a corpus of tens of
        # millions of tokens fits in a few GB.
        arrays = ts.as_dict()
        chunks.append({**{k: arrays[k].astype(np.int32 if k == "word_idx" else np.int16) for k in KEYS},
                       "words": " ".join(ts.words)})
        i = j
    return chunks, counts, drops


def chunk_words(chunk: dict) -> list[str]:
    """A chunk's words (stored as one space-separated string; a list also works)."""
    w = chunk["words"]
    return (w.split(" ") if w else []) if isinstance(w, str) else list(w)


def word_targets(chunk: dict, vocab: dict[str, int]) -> np.ndarray:
    """The word id on each syllable's vowel, IGNORE elsewhere."""
    wid = np.array([vocab.get(w, IGNORE) for w in chunk_words(chunk)] + [IGNORE], dtype=np.int64)
    out = wid[chunk["word_idx"]]                         # word_idx -1 -> the trailing IGNORE
    out[chunk["role"] != R_NUCLEUS] = IGNORE
    return out


def mask_words(chunk: dict, rng: np.random.Generator, p: float, n_symbols: int, mask_id: int):
    """Whole-word masking. -> (sym, tone_mark, symbol targets)."""
    sym, tm, widx = chunk["sym"].copy(), chunk["tone_mark"].copy(), chunk["word_idx"]
    n_words = len(chunk_words(chunk))
    picked = rng.random(n_words) < p
    if n_words and not picked.any():
        picked[rng.integers(n_words)] = True
    sel = np.zeros(len(sym), dtype=bool)
    ok = widx >= 0
    sel[ok] = picked[widx[ok]]
    target = np.where(sel, sym, IGNORE)
    u = rng.random(len(sym))
    to_mask = sel & (u < 0.8)
    to_rand = sel & (u >= 0.8) & (u < 0.9)
    sym[to_mask] = mask_id
    tm[to_mask] = 0
    sym[to_rand] = rng.integers(len(SPECIALS), n_symbols, size=int(to_rand.sum()))
    return sym, tm, target


def make_batch(chunks: list[dict], vocab: dict, rng, p: float, n_symbols: int, mask_id: int, masked: bool = True):
    N = max(len(c["sym"]) for c in chunks)
    B = len(chunks)
    out = {k: torch.zeros(B, N, dtype=torch.long) for k in ("sym", "role", "sylpos", "tone_mark")}
    sym_t = torch.full((B, N), IGNORE, dtype=torch.long)
    word_t = torch.full((B, N), IGNORE, dtype=torch.long)
    x_mask = torch.zeros(B, N, dtype=torch.bool)
    for b, c in enumerate(chunks):
        n = len(c["sym"])
        if masked:
            sym, tm, tgt = mask_words(c, rng, p, n_symbols, mask_id)
        else:
            sym, tm, tgt = c["sym"], c["tone_mark"], np.full(n, IGNORE)
        out["sym"][b, :n] = torch.from_numpy(sym)
        out["tone_mark"][b, :n] = torch.from_numpy(tm)
        out["role"][b, :n] = torch.from_numpy(c["role"])
        out["sylpos"][b, :n] = torch.from_numpy(c["sylpos"])
        sym_t[b, :n] = torch.from_numpy(tgt)
        word_t[b, :n] = torch.from_numpy(word_targets(c, vocab))
        x_mask[b, :n] = True
    return out, x_mask, sym_t, word_t


class LengthBatcher:
    """Random batches of similar length under a token budget."""

    def __init__(self, chunks: list[dict], max_batch_tokens: int, seed: int):
        self.chunks = sorted(chunks, key=lambda c: len(c["sym"]))
        self.budget = max_batch_tokens
        self.rng = random.Random(seed)
        self.batches = []
        cur, longest = [], 0
        for i, c in enumerate(self.chunks):
            longest_new = max(longest, len(c["sym"]))
            if cur and longest_new * (len(cur) + 1) > self.budget:
                self.batches.append(cur)
                cur, longest_new = [], len(c["sym"])
            cur.append(i)
            longest = longest_new
        if cur:
            self.batches.append(cur)

    def __iter__(self):
        while True:
            order = list(range(len(self.batches)))
            self.rng.shuffle(order)
            for b in order:
                yield [self.chunks[i] for i in self.batches[b]]


@torch.no_grad()
def evaluate(model, chunks, vocab, args, n_symbols, mask_id) -> dict:
    model.eval()
    rng = np.random.default_rng(1234)
    sym_ok = sym_n = wm_ok = wm_n = wu_ok = wu_n = 0
    loss_s = loss_w = 0.0
    for i in range(0, len(chunks), 32):
        tok, x_mask, sym_t, word_t = make_batch(chunks[i:i + 32], vocab, rng, args.mask_p, n_symbols, mask_id)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(args.bf16)):
            h = model(tok, x_mask)
            ls, lw = model.heads(h)
        ls, lw = ls.float(), lw.float()
        m = sym_t != IGNORE
        sym_ok += int((ls.argmax(-1)[m] == sym_t[m]).sum())
        sym_n += int(m.sum())
        loss_s += float(F.cross_entropy(ls[m], sym_t[m], reduction="sum"))
        wv = word_t != IGNORE
        pred = lw.argmax(-1)
        wm_ok += int((pred[wv & m] == word_t[wv & m]).sum())
        wm_n += int((wv & m).sum())
        wu_ok += int((pred[wv & ~m] == word_t[wv & ~m]).sum())
        wu_n += int((wv & ~m).sum())
        loss_w += float(F.cross_entropy(lw[wv], word_t[wv], reduction="sum"))
    model.train()
    return {"sym_acc_masked": sym_ok / max(sym_n, 1), "word_acc_masked": wm_ok / max(wm_n, 1),
            "word_acc_unmasked": wu_ok / max(wu_n, 1), "sym_loss": loss_s / max(sym_n, 1),
            "word_loss": loss_w / max(wm_n + wu_n, 1)}


def release_memory() -> None:
    """Hand the heap that corpus preparation freed back to the system (glibc keeps it otherwise)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc
        pass


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", nargs="*", default=[], help="plain text files, one paragraph per line")
    ap.add_argument("--manifest", nargs="*", default=[], help="TTS manifests whose transcripts are added (train only)")
    ap.add_argument("--exclude", nargs="*", default=[], help="manifests whose sentences must not be seen (val, test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="continue from this checkpoint (keeps its word list)")
    ap.add_argument("--start_step", type=int, default=0,
                    help="with --init of a stopped run's last.pt and the same arguments: carry on its learning-rate "
                         "schedule and data order from this step")
    ap.add_argument("--n_words", type=int, default=8000)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--min_words", type=int, default=3)
    ap.add_argument("--max_unk", type=float, default=0.02)
    ap.add_argument("--mask_p", type=float, default=0.15)
    ap.add_argument("--d", type=int, default=DEFAULT_ARCH["d"])
    ap.add_argument("--layers", type=int, default=DEFAULT_ARCH["layers"])
    ap.add_argument("--heads", type=int, default=DEFAULT_ARCH["heads"])
    ap.add_argument("--kernel", type=int, default=DEFAULT_ARCH["kernel"])
    ap.add_argument("--dropout", type=float, default=DEFAULT_ARCH["dropout"])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch_tokens", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--word_weight", type=float, default=1.0)
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--bf16", type=int, default=1, help="bfloat16 autocast (fast on CPUs with AMX/AVX-512 BF16)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    exclude = excluded_texts(args.exclude)
    chunks, counts, drops = build_corpus(read_lines(args.text, args.manifest), exclude, args.max_tokens,
                                         args.min_words, args.max_unk)
    init = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    words = init["words"] if init else [w for w, _ in counts.most_common(args.n_words)]
    vocab = {w: i for i, w in enumerate(words)}
    random.Random(args.seed).shuffle(chunks)
    n_val = max(1, int(len(chunks) * args.val_frac))
    val, train = chunks[:n_val], chunks[n_val:]
    n_tok = sum(len(c["sym"]) for c in train)
    covered = sum(counts[w] for w in words) / max(1, sum(counts.values()))
    stats = {"chunks_train": len(train), "chunks_val": len(val), "tokens_train": n_tok,
             "word_types": len(counts), "vocab": len(words), "vocab_coverage": round(covered, 4),
             "excluded_sentences": len(exclude), "drops": dict(drops), "prep_s": round(time.time() - t0, 1)}
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    release_memory()

    n_symbols = len(PARSER_SYMBOLS)
    arch = init["arch"] if init else {"n_symbols": n_symbols, "n_roles": len(ROLES), "n_words": len(words),
                                      "d": args.d, "layers": args.layers, "heads": args.heads,
                                      "kernel": args.kernel, "dropout": args.dropout}
    model = SyllableBERT(**arch)
    if init:
        model.load_state_dict(init["model"])
    mask_id = model.mask_id
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)

    rng = np.random.default_rng(args.seed)
    batches = iter(LengthBatcher(train, args.batch_tokens, args.seed))
    for _ in range(args.start_step):
        next(batches)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    best = None
    t0 = time.time()
    for step in range(args.start_step, args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        tok, x_mask, sym_t, word_t = make_batch(next(batches), vocab, rng, args.mask_p, n_symbols, mask_id)
        wsel = word_t != IGNORE
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(args.bf16)):
            h = model(tok, x_mask)
            ls, lw = model.sym_head(h), model.word_head(h[wsel])
        loss_s = F.cross_entropy(ls.float().transpose(1, 2), sym_t, ignore_index=IGNORE)
        loss_w = F.cross_entropy(lw.float(), word_t[wsel])
        loss = loss_s + args.word_weight * loss_w
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "loss_sym": round(loss_s.item(), 4), "loss_word": round(loss_w.item(), 4),
                   "lr": round(lr_at(step, args), 7), "s_per_step": round((time.time() - t0) / (step + 1 - args.start_step), 3)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = {"step": step + 1, **{k: round(v, 4) for k, v in evaluate(model, val, vocab, args, n_symbols,
                                                                          mask_id).items()}}
            print(json.dumps(ev), flush=True)
            log.write(json.dumps({"eval": ev}) + "\n")
            log.flush()
            ck = {"model": model.state_dict(), "arch": arch, "words": words, "symbols": PARSER_SYMBOLS,
                  "step": step + 1, "eval": ev, "corpus": stats, "args": vars(args)}
            torch.save(ck, out / "last.pt")
            score = ev["sym_loss"] + args.word_weight * ev["word_loss"]
            if best is None or score < best:
                best = score
                torch.save(ck, out / "bert.pt")


if __name__ == "__main__":
    main()
