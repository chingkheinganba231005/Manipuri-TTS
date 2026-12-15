"""Is the written inherent vowel spoken? Recordings against a trained model.

    python scripts/silent_vowels.py --ckpt runs/final/best_asr.pt --data_dir data/rasa_mni --n 2500
    python scripts/silent_vowels.py ... --words "[ꯩꯧ]ꯔ[ꯕꯒ]" --detail     # only recordings with such words

A consonant letter without a vowel sign carries the inherent vowel /ə/, but in
loanwords and names it is often not spoken (ꯃꯅꯤꯄꯨꯔ "Manipur", ꯁꯔꯀꯥꯔ "sarkar").
The parser keeps the vowel as its own token and leaves its length to the model.
This script checks both sides on training recordings. For every open inherent
vowel (word-final, or before another consonant letter) it takes:

* the frames the alignment (MAS) gives it in the recording;
* the frames the model's duration predictor gives it.

It groups them by the consonant letter and by what precedes that letter:
word start, an Apun cluster, a Lonsum coda, a bare consonant, a consonant
with a vowel sign, or a vowel letter.

A vowel of 2 frames (21 ms) or less is not heard as a syllable. Even plainly
spoken vowels (after ꯕ, ꯅ, ꯗ, ꯒ) measure that short about 10 % of the time,
which is the noise floor of the alignment. The border between a tapped ꯔ and
a short vowel is not sharp, so the table also gives the consonant and the
vowel together.
"""

from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meiteilon.data.dataset import TTSDataset, collate, to_device  # noqa: E402
from meiteilon.frontend import charset as cs  # noqa: E402
from meiteilon.frontend.syllabify import word_to_phones  # noqa: E402
from meiteilon.frontend.tokenizer import R_NUCLEUS, Tokenizer  # noqa: E402
from meiteilon.model.modules import sequence_mask  # noqa: E402
from meiteilon.model.phrasing import boundary_mask, break_targets  # noqa: E402
from meiteilon.utils import load_model  # noqa: E402

REFERENCE = "ꯕꯅꯗꯒ"   # letters whose inherent vowel is plainly spoken (native suffixes)


def open_inherent_vowels(word: str, detail: bool = False) -> list[tuple[int, str, str, str]]:
    """(phone index, consonant letter, position, preceded by) for each open inherent vowel of a word.
    With detail, "preceded by" names the vowel sign or vowel letter before the consonant."""
    phones, chars, out = word_to_phones(word), list(word), []
    for p_i, ph in enumerate(phones):
        if not (ph.is_vowel and ph.sym == cs.INHERENT) or ph.start == 0 or chars[ph.start - 1] not in cs.MAPUM:
            continue
        nxt = chars[ph.end] if ph.end < len(chars) else None
        if not (nxt is None or nxt in cs.MAPUM):
            continue                      # closed by a Lonsum, followed by an off-glide or Atiya
        if p_i + 1 < len(phones) and phones[p_i + 1].lonsum:
            continue
        ci = ph.start - 1
        prev = chars[ci - 1] if ci > 0 else None
        if prev is None:
            before = "word start"
        elif prev == cs.APUN_IYEK:
            before = "Apun cluster"
        elif prev in cs.LONSUM or prev == cs.NUNG:
            before = "Lonsum coda"
        elif prev in cs.MAPUM:
            before = "bare consonant"
        elif prev in cs.VOWEL_SIGNS:
            before = "consonant + vowel sign" if ci > 1 and chars[ci - 2] in cs.MAPUM else "vowel"
        else:
            before = "vowel"
        if detail and before in ("consonant + vowel sign", "vowel"):
            before += " " + prev
        out.append((p_i, chars[ci], "final" if nxt is None else "medial", before))
    return out


@torch.no_grad()
def measure(ckpt: str, data_dir: str, n: int, seed: int = 7, words: str | None = None,
            detail: bool = False) -> tuple[list[dict], float]:
    """The open inherent vowels of n training recordings (only those whose text matches the
    regular expression `words`, if given), and the frame length in ms."""
    model, cfg, meta = load_model(ckpt, "cpu")
    tok = Tokenizer(meta["tokenizer"])
    ds = TTSDataset(data_dir, "train", tok, meta, min_pause_frames=model.min_pause_frames)
    a_id = tok.id(cs.INHERENT)
    rows = []
    pool = np.arange(len(ds))
    if words:
        pool = np.array([i for i, r in enumerate(ds.rows) if re.search(words, r["text"])], dtype=int)
    for i in pool[np.random.default_rng(seed).permutation(len(pool))][:n]:
        row = ds.rows[int(i)]
        ts = tok(row["text"])
        b = to_device(collate([ds[int(i)]]), "cpu")
        mas = model.align(b, cfg.train.mas_backend).float()
        tk = b["tokens"]
        x_mask = sequence_mask(b["x_lengths"], tk["sym"].shape[1])
        g = model.global_cond(b["speaker"], b["style"])
        h, _ = model.encoder(tk, x_mask, g)
        e = 0.0
        if model.breaks is not None:          # gaps teacher-forced from the recording, as in training
            bnd = boundary_mask(tk, x_mask)
            e = model.phrase(tk, x_mask, bnd, break_targets(mas, bnd, model.frame_ms, model.cfg.break_ms))
        pred = torch.exp(model.duration((h + e).to(h.dtype), x_mask, g).float())[0].numpy()
        mas = mas[0].numpy()
        for w, word in enumerate(ts.words):
            idx = np.where(ts.word_idx == w)[0]
            if len(word_to_phones(word)) != len(idx):
                continue
            for p_i, cons, pos, before in open_inherent_vowels(word, detail):
                t = idx[p_i]
                if ts.sym[t] == a_id and ts.role[t] == R_NUCLEUS and p_i > 0:
                    rows.append({"word": word, "cons": cons, "pos": pos, "before": before,
                                 "frames": float(mas[t]), "pred": float(pred[t]),
                                 "cons_frames": float(mas[t - 1]), "cons_pred": float(pred[t - 1])})
    return rows, model.frame_ms


def report(rows: list[dict], letters: str, frame_ms: float) -> str:
    groups = collections.defaultdict(list)
    for r in rows:
        if r["cons"] in letters:
            groups[(r["cons"], r["pos"], r["before"])].append(r)
        elif r["cons"] in REFERENCE:
            groups[("ref", "", "spoken reference: " + REFERENCE)].append(r)
    lines = ["| letter | position | preceded by | n | vowel, recordings (median ms) | 21 ms or less | vowel, model "
             "| consonant + vowel, recordings | consonant + vowel, model | most frequent words |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(groups, key=lambda k: (k[0] == "ref", k[0], k[1], -len(groups[k]))):
        g = groups[k]
        f = np.array([r["frames"] for r in g])
        p = np.array([r["pred"] for r in g])
        cf = f + np.array([r["cons_frames"] for r in g])
        cp = p + np.array([r["cons_pred"] for r in g])
        words = " ".join(w for w, _ in collections.Counter(r["word"] for r in g).most_common(4)) if k[0] != "ref" else ""
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(g)} | {np.median(f) * frame_ms:.0f} | {100 * np.mean(f <= 2):.0f} % "
                     f"| {np.median(p) * frame_ms:.0f} | {np.median(cf) * frame_ms:.0f} | {np.median(cp) * frame_ms:.0f} | {words} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n", type=int, default=2500, help="training recordings to align")
    ap.add_argument("--letters", default="ꯔꯁ")
    ap.add_argument("--words", help="only recordings whose text matches this regular expression")
    ap.add_argument("--detail", action="store_true", help="split the rows by the vowel before the consonant")
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows, frame_ms = measure(a.ckpt, a.data_dir, a.n, words=a.words, detail=a.detail)
    print(report(rows, a.letters, frame_ms))


if __name__ == "__main__":
    main()
