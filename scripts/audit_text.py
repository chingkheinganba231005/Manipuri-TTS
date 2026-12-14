"""Audit the text frontend on a corpus, for review by native speakers.

    python scripts/audit_text.py --manifest data/rasa_mni/train.jsonl --out audit/
    python scripts/audit_text.py --text_file sentences.txt --out audit/
    python scripts/audit_text.py --text "ꯃꯅꯤꯄꯨꯔꯗꯥ ꯇꯔꯥ ꯃꯊꯣꯏ"

Writes:
    word_parses.tsv     the most frequent words with their syllable parse
                        (onset / nucleus / off-glide / coda): check these first
    unusual_parses.tsv  words whose parse used a rare rule: epenthetic vowels,
                        onset clusters, long codas, Lum Iyek, glide + coda
    numbers.tsv         every number in the text and how it is read out
    sentences.md        random sentences: original, normalized, syllables
    summary.txt         counts: syllable shapes, codas, unknown characters
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meiteilon.frontend import charset as cs  # noqa: E402
from meiteilon.frontend.normalize import normalize_text  # noqa: E402
from meiteilon.frontend.numbers import NUMBER_WORDS_NEED_REVIEW, expand_numbers  # noqa: E402
from meiteilon.frontend.syllabify import normalize_word, syllabify_word  # noqa: E402

NUMBER_RE = re.compile(r"[0-9꯰-꯹][0-9꯰-꯹,.]*")


def parse_str(word: str) -> str:
    out = []
    for s in syllabify_word(normalize_word(word)):
        onset = "".join(s.onset).lower() or "∅"
        rhyme = s.nucleus.lower() + (s.glide.lower() if s.glide else "") + "".join(s.coda).lower()
        mark = "ˀ" if s.tone_mark else ""
        ep = "*" if s.epenthetic else ""
        out.append(f"{onset}.{rhyme}{mark}{ep}")
    return " | ".join(out)


def shape(s) -> str:
    return "C" * len(s.onset) + "V" + ("G" if s.glide else "") + "C" * len(s.coda)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", nargs="*", default=[], help="jsonl manifests with a 'text' field")
    ap.add_argument("--text_file", default=None)
    ap.add_argument("--text", default=None, help="parse one sentence and print it")
    ap.add_argument("--out", default="audit")
    ap.add_argument("--top", type=int, default=2000)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    if args.text:
        norm = normalize_text(args.text)
        print("normalized:", norm.to_string())
        for w in norm.words:
            print(f"  {w}\t{parse_str(w)}")
            for s in syllabify_word(normalize_word(w)):
                print(f"      {s.describe()}")
        if norm.unknown:
            print("not spoken:", dict(norm.unknown))
        return

    texts: list[str] = []
    for m in args.manifest:
        with open(m, encoding="utf-8") as fh:
            texts += [json.loads(line)["text"] for line in fh if line.strip()]
    if args.text_file:
        texts += [ln.strip() for ln in Path(args.text_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not texts:
        raise SystemExit("no input: give --manifest, --text_file or --text")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    words: Counter = Counter()
    unknown: Counter = Counter()
    shapes: Counter = Counter()
    codas: Counter = Counter()
    numbers: Counter = Counter()
    unusual: dict[str, set] = defaultdict(set)
    for t in texts:
        for num in NUMBER_RE.findall(t):
            numbers[num.rstrip(",.")] += 1
        norm = normalize_text(t)
        unknown.update(norm.unknown)
        for w in norm.words:
            words[w] += 1
    for w, n in words.items():
        syls = syllabify_word(normalize_word(w))
        for s in syls:
            shapes[shape(s)] += n
            codas["".join(s.coda) or "-"] += n
            if s.epenthetic:
                unusual["epenthetic vowel"].add(w)
            if len(s.onset) > 1:
                unusual["onset cluster"].add(w)
            if len(s.coda) > 1:
                unusual["two-consonant coda"].add(w)
            if s.glide and s.coda:
                unusual["off-glide + coda"].add(w)
            if s.tone_mark:
                unusual["Lum Iyek"].add(w)
        if cs.APUN_IYEK in w:
            unusual["Apun Iyek"].add(w)

    with open(out / "word_parses.tsv", "w", encoding="utf-8") as fh:
        fh.write("word\tcount\tparse (onset.rhyme | ...; ˀ = Lum Iyek, * = inserted vowel)\tok?\n")
        for w, n in words.most_common(args.top):
            fh.write(f"{w}\t{n}\t{parse_str(w)}\t\n")
    with open(out / "unusual_parses.tsv", "w", encoding="utf-8") as fh:
        fh.write("rule\tword\tcount\tparse\tok?\n")
        for rule, ws in sorted(unusual.items()):
            for w in sorted(ws, key=lambda x: -words[x])[:200]:
                fh.write(f"{rule}\t{w}\t{words[w]}\t{parse_str(w)}\t\n")
    with open(out / "numbers.tsv", "w", encoding="utf-8") as fh:
        fh.write("number\tcount\treading\tok?\n")
        for num, n in numbers.most_common():
            fh.write(f"{num}\t{n}\t{expand_numbers(num).strip()}\t\n")
    rng = random.Random(args.seed)
    lines = ["# Sample sentences", ""]
    for t in rng.sample(texts, min(args.samples, len(texts))):
        norm = normalize_text(t)
        lines += [f"**{t}**", "", f"normalized: {norm.to_string()}", ""]
        lines += [f"- {w}: {parse_str(w)}" for w in norm.words]
        lines.append("")
    (out / "sentences.md").write_text("\n".join(lines), encoding="utf-8")
    total = sum(shapes.values())
    summary = [f"sentences: {len(texts)}", f"word types: {len(words)}, tokens: {sum(words.values())}",
               f"syllables: {total}", "", "syllable shapes:"]
    summary += [f"  {k}\t{v}\t{v / total:.1%}" for k, v in shapes.most_common(15)]
    summary += ["", "codas:"] + [f"  {k}\t{v}" for k, v in codas.most_common(20)]
    summary += ["", "characters that are not spoken (dropped):"]
    summary += [f"  U+{ord(c):04X} {c!r}\t{n}" for c, n in unknown.most_common(40)]
    summary += ["", "unusual rules: " + ", ".join(f"{k} {len(v)} words" for k, v in sorted(unusual.items()))]
    if NUMBER_WORDS_NEED_REVIEW:
        summary += ["", "NOTE: number words are not yet confirmed by a native speaker; check numbers.tsv."]
    (out / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nwrote {out}/word_parses.tsv, unusual_parses.tsv, numbers.tsv, sentences.md, summary.txt")


if __name__ == "__main__":
    main()
