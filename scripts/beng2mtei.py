"""Bengali-script Manipuri -> Meitei Mayek, to grow Meitei Mayek text corpora.

Most Manipuri text online is in the Bengali script; Meitei Mayek text is scarce.
Most letters map one to one. The ambiguity is the bare consonant (no vowel
sign, no hasanta): Bengali-script Manipuri writes both a syllable with the
inherent vowel and a coda that way (মরমদি = ma.ram.di, ꯃꯔꯝꯗꯤ), and a final -া
is sometimes dropped in Meitei Mayek. Every reading is generated; the chosen
one is the most frequent attested Meitei Mayek word among them, else the best
under a character 6-gram model of native Meitei Mayek text.

    python scripts/beng2mtei.py build-lm lm.json.gz wiki_meitei.txt transcripts.txt
    python scripts/beng2mtei.py convert lm.json.gz out.txt corpus.parquet ...   # or .txt files
    python scripts/beng2mtei.py filter lm.json.gz out.txt clean.txt --min_attested 0.6
    # and back, for systems that read Bengali-script Manipuri
    python scripts/beng2mtei.py build-reverse lm.json.gz rev.json.gz corpus.parquet
    python scripts/beng2mtei.py to-beng meitei.txt bengali.txt --lexicon rev.json.gz

`filter` keeps lines that are Meitei Mayek only (no leftover Latin or Bengali
letters, no syllable broken by a stray sign), have at least 4 words of which at
least --min_attested occur in the native text, and drops duplicates.

On the MWirelabs Meitei monolingual corpus (1.77 M Bengali-script sentences,
CC BY-SA 4.0) with a model of Manipuri Wikipedia and the Rasa transcripts:
72 % of the 40.7 M converted words are attested native spellings (56 % had a
single reading, 32 % were resolved by the vocabulary, 12 % by the character
model; Rasa's own test transcripts reach 92 % on the same vocabulary), and
filtering keeps 1.22 M sentences, 21.4 M words.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json
import math
import re
import unicodedata

NUKTA = "়"
HASANTA = "্"
# consonant -> (full letter, lonsum or None)
CONS = {
    "ক": ("ꯀ", "ꯛ"), "খ": ("ꯈ", None), "গ": ("ꯒ", None), "ঘ": ("ꯘ", None), "ঙ": ("ꯉ", "ꯡ"),
    "চ": ("ꯆ", None), "ছ": ("ꯆ", None), "জ": ("ꯖ", None), "ঝ": ("ꯓ", None), "ঞ": ("ꯅ", "ꯟ"),
    "ট": ("ꯇ", "ꯠ"), "ঠ": ("ꯊ", None), "ড": ("ꯗ", None), "ঢ": ("ꯙ", None), "ণ": ("ꯅ", "ꯟ"),
    "ত": ("ꯇ", "ꯠ"), "থ": ("ꯊ", None), "দ": ("ꯗ", None), "ধ": ("ꯙ", None), "ন": ("ꯅ", "ꯟ"),
    "প": ("ꯄ", "ꯞ"), "ফ": ("ꯐ", None), "ব": ("ꯕ", None), "ভ": ("ꯚ", None), "ম": ("ꯃ", "ꯝ"),
    "য": ("ꯌ", None), "র": ("ꯔ", None), "ল": ("ꯂ", "ꯜ"), "শ": ("ꯁ", None), "ষ": ("ꯁ", None),
    "স": ("ꯁ", None), "হ": ("ꯍ", None), "ৱ": ("ꯋ", None), "ৰ": ("ꯔ", None),
    "ড়": ("ꯔ", None), "ঢ়": ("ꯔ", None), "য়": ("ꯌ", "ꯏ"),
}
SIGNS = {"া": "ꯥ", "ি": "ꯤ", "ী": "ꯤ", "ু": "ꯨ", "ূ": "ꯨ", "ৃ": "꯭ꯔꯤ", "ে": "ꯦ", "ৈ": "ꯩ", "ো": "ꯣ", "ৌ": "ꯧ"}
VOWELS = {"অ": "ꯑ", "আ": "ꯑꯥ", "ই": "ꯏ", "ঈ": "ꯏ", "উ": "ꯎ", "ঊ": "ꯎ", "ঋ": "ꯔꯤ", "এ": "ꯑꯦ", "ঐ": "ꯑꯩ",
          "ও": "ꯑꯣ", "ঔ": "ꯑꯧ"}
FINALS = {"ৎ": "ꯠ", "ং": "ꯡ", "ঃ": "", "ঁ": ""}
DIGITS = {chr(0x09E6 + i): chr(0xABF0 + i) for i in range(10)}
PUNCT = {"।": "꯫", "৷": "꯫", "॥": "꯫"}
CLUSTER_SECOND = set("রযলৱ")  # C + hasanta + these: an onset cluster, written with apun iyek
BENG = re.compile(r"[ঀ-৿]+")
MEITEI_WORD = re.compile(r"[ꯀ-ꯪ꯬꯭]+")
MAX_AMBIGUOUS = 8


def _units(word: str) -> list[str]:
    """Characters, with nukta letters joined (ড় ঢ় য়)."""
    out = []
    for ch in word:
        if ch == NUKTA and out:
            out[-1] = out[-1] + NUKTA
        else:
            out.append(ch)
    return [{"ড" + NUKTA: "ড়", "ঢ" + NUKTA: "ঢ়", "য" + NUKTA: "য়"}.get(u, u) for u in out]


def readings(word: str) -> list[str]:
    """Every Meitei Mayek spelling of a Bengali-script word (bare codas ambiguous)."""
    u = _units(unicodedata.normalize("NFC", word))
    parts: list[list[str]] = []
    vowel_before = False  # does the output so far end in a vowel (a coda may follow)?
    i = 0
    while i < len(u):
        c = u[i]
        nxt = u[i + 1] if i + 1 < len(u) else ""
        if c in CONS:
            full, lon = CONS[c]
            if nxt in SIGNS:
                if c == "য়":
                    full = "ꯌ"
                if nxt == "া" and i + 2 == len(u) and parts:  # final -া: Meitei Mayek often writes it bare
                    parts.append([full + SIGNS[nxt], full])
                else:
                    parts.append([full + SIGNS[nxt]])
                vowel_before = True
                i += 2
                continue
            if nxt == HASANTA:
                after = u[i + 2] if i + 2 < len(u) else ""
                if after in CLUSTER_SECOND or lon is None or not vowel_before:
                    parts.append([full + "꯭"] if after else [lon or full])
                    vowel_before = False if after else vowel_before
                else:
                    parts.append([lon])
                    vowel_before = False
                i += 2
                continue
            # bare consonant: inherent vowel, or a coda after a vowel
            if c == "য়":
                parts.append(["ꯏ"] if vowel_before else ["ꯌ"])
                vowel_before = True
            elif lon is not None and vowel_before and nxt not in FINALS:
                at_end = nxt not in CONS and nxt not in VOWELS
                parts.append([lon] if at_end else [full, lon])
                vowel_before = not at_end  # either reading: ambiguity resolved later
            else:
                parts.append([full])
                vowel_before = True
            i += 1
            continue
        if c in VOWELS:
            parts.append([VOWELS[c]])
            vowel_before = True
        elif c in FINALS:
            parts.append([FINALS[c]])
            vowel_before = False
        elif c in SIGNS:  # a stray sign
            parts.append([SIGNS[c]])
            vowel_before = True
        elif c in DIGITS:
            parts.append([DIGITS[c]])
        elif c == HASANTA:
            pass
        else:
            parts.append([c])
        i += 1
    ambiguous = sum(len(p) > 1 for p in parts)
    if ambiguous > MAX_AMBIGUOUS:
        parts = [p[:1] for p in parts]
    return ["".join(x) for x in itertools.product(*parts)]


class CharLM:
    """Character n-gram (stupid backoff) over Meitei Mayek words, plus word counts."""

    def save(self, path: str) -> None:
        data = {"n": self.n, "words": dict(self.words), "counts": [dict(c) for c in self.counts]}
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharLM":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        lm = cls(data["n"])
        lm.words = collections.Counter(data["words"])
        lm.counts = [collections.Counter(c) for c in data["counts"]]
        return lm

    def __init__(self, n: int = 6):
        self.n = n
        self.counts: list[collections.Counter] = [collections.Counter() for _ in range(n + 1)]
        self.words: collections.Counter = collections.Counter()

    def add(self, word: str, k: int = 1) -> None:
        self.words[word] += k
        s = "^" * (self.n - 1) + word + "$"
        for i in range(self.n - 1, len(s)):
            for order in range(1, self.n + 1):
                self.counts[order][s[i - order + 1: i + 1]] += k

    def score(self, word: str) -> float:
        s = "^" * (self.n - 1) + word + "$"
        total = sum(self.counts[1].values())
        lp = 0.0
        for i in range(self.n - 1, len(s)):
            p, back = 0.0, 1.0
            for order in range(self.n, 0, -1):
                g = s[i - order + 1: i + 1]
                h = self.counts[order - 1][g[:-1]] if order > 1 else total
                if self.counts[order][g] and h:
                    p = back * self.counts[order][g] / h
                    break
                back *= 0.4
            lp += math.log(p or 1e-12)
        return lp


def choose(word: str, lm: CharLM, cache: dict) -> tuple[str, str]:
    """(Meitei Mayek spelling, how it was chosen: 'unique' | 'vocab' | 'lm')."""
    if word in cache:
        return cache[word]
    cands = readings(word)
    if len(cands) == 1:
        res = (cands[0], "unique")
    else:
        known = [c for c in cands if lm.words[c]]
        if known:
            res = (max(known, key=lambda c: lm.words[c]), "vocab")
        else:
            res = (max(cands, key=lm.score), "lm")
    cache[word] = res
    return res


def convert_line(line: str, lm: CharLM, cache: dict, stats: collections.Counter) -> str:
    def sub(m):
        out, how = choose(m.group(0), lm, cache)
        stats[how] += 1
        stats["known" if lm.words[out] else "novel"] += 1
        return out
    # Joiners split words in the middle (র‍্য); NFC joins split vowel signs (ে + ৗ = ৌ).
    line = unicodedata.normalize("NFC", line.replace("\u200d", "").replace("\u200c", ""))
    line = "".join(PUNCT.get(ch, ch) for ch in line)
    return BENG.sub(sub, line)


SIGN_START = set("ꯣꯤꯥꯦꯧꯨꯩꯪ꯬꯭")  # a word starting with one of these is a broken syllable (not ꯫, the full stop)
ALLOWED = re.compile(r"^[\uabc0-\uabff\s\.,;:!?'\"()\-–—‘’“”/%]+$")


def keep_line(line: str, lm: CharLM, min_attested: float = 0.6, min_words: int = 4) -> str | None:
    """The cleaned line if it is good pretraining text, else None."""
    line = unicodedata.normalize("NFC", " ".join(line.split()))
    if not line or not ALLOWED.match(line):
        return None
    words = MEITEI_WORD.findall(line)
    if len(words) < min_words or any(w[0] in SIGN_START for w in line.split()):
        return None
    attested = sum(lm.words[w.replace("ꯢ", "ꯏ")] > 0 for w in words) / len(words)
    return line if attested >= min_attested else None


# ---------------------------------------------------------------- Meitei Mayek -> Bengali script
# For systems trained on Bengali-script Manipuri (benchmarks). A word is looked
# up in a lexicon built by converting a Bengali-script corpus (each Meitei Mayek
# spelling keeps its most frequent Bengali source); other words go by rule:
# dental and short-vowel letters, a coda letter before a consonant becomes a
# conjunct (hasanta), and a final bare consonant is written with -া, as
# Bengali-script Manipuri writes the suffixes -ba, -da, -na.
M2B_CONS = {"ꯀ": "ক", "ꯈ": "খ", "ꯒ": "গ", "ꯘ": "ঘ", "ꯉ": "ঙ", "ꯆ": "চ", "ꯖ": "জ", "ꯓ": "ঝ", "ꯇ": "ত",
            "ꯊ": "থ", "ꯗ": "দ", "ꯙ": "ধ", "ꯅ": "ন", "ꯄ": "প", "ꯐ": "ফ", "ꯕ": "ব", "ꯚ": "ভ", "ꯃ": "ম",
            "ꯌ": "য়", "ꯔ": "র", "ꯂ": "ল", "ꯁ": "স", "ꯍ": "হ", "ꯋ": "ৱ"}
M2B_CODA = {"ꯛ": "ক", "ꯜ": "ল", "ꯝ": "ম", "ꯞ": "প", "ꯟ": "ন", "ꯠ": "ত", "ꯡ": "ং", "ꯢ": "ই"}
M2B_SIGNS = {"ꯥ": "া", "ꯤ": "ি", "ꯨ": "ু", "ꯦ": "ে", "ꯩ": "ৈ", "ꯣ": "ো", "ꯧ": "ৌ"}
M2B_AFTER_A = {"ꯥ": "আ", "ꯤ": "ই", "ꯨ": "উ", "ꯦ": "এ", "ꯩ": "ঐ", "ꯣ": "ও", "ꯧ": "ঔ"}
M2B_OTHER = {"ꯏ": "ই", "ꯎ": "উ", "ꯪ": "ং", "꯬": "", "꯫": "।", **{chr(0xABF0 + i): chr(0x09E6 + i) for i in range(10)}}


def mtei_word_to_beng(word: str) -> str:
    """One Meitei Mayek word in Bengali script, by rule."""
    out, i, n = [], 0, len(word)
    while i < n:
        ch = word[i]
        nxt = word[i + 1] if i + 1 < n else ""
        if ch in M2B_CONS:
            out.append(M2B_CONS[ch])
            if nxt == "꯭":
                out.append(HASANTA)
                i += 1
            elif nxt in M2B_SIGNS:
                out.append(M2B_SIGNS[nxt])
                i += 1
            elif not nxt:
                out.append("া")
        elif ch == "ꯑ":
            if nxt in M2B_AFTER_A:
                out.append(M2B_AFTER_A[nxt])
                i += 1
            else:
                out.append("অ")
        elif ch in M2B_CODA:
            if ch == "ꯠ" and not nxt:
                out.append("ৎ")
            else:
                out.append(M2B_CODA[ch])
                if ch not in "ꯡꯢ" and nxt in M2B_CONS:
                    out.append(HASANTA)
        else:
            out.append(M2B_OTHER.get(ch, ch))
        i += 1
    return "".join(out)


def mtei_to_beng(text: str, lexicon: dict | None = None) -> str:
    """Meitei Mayek text in Bengali script: lexicon spellings where known, else by rule."""
    lexicon = lexicon or {}

    def sub(m):
        w = m.group(0)
        return lexicon.get(w) or lexicon.get(w.replace("ꯢ", "ꯏ")) or mtei_word_to_beng(w)
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"[ꯀ-꯹]+", sub, text)


def build_reverse_lexicon(texts, lm: "CharLM", min_count: int = 2) -> dict:
    """Meitei Mayek spelling -> its most frequent Bengali-script source word in `texts`."""
    counts: collections.Counter = collections.Counter()
    for text in texts:
        text = unicodedata.normalize("NFC", text.replace("\u200d", "").replace("\u200c", ""))
        counts.update(BENG.findall(text))
    cache: dict = {}
    best: dict = {}
    for b, c in counts.most_common():
        if c < min_count:
            break
        m = choose(b, lm, cache)[0]
        if m not in best:  # most_common order: the first source seen is the most frequent
            best[m] = b
    return best


def _texts(path: str):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=20000, columns=["text"]):
            yield from (t or "" for t in batch.column(0).to_pylist())
    else:
        with open(path, encoding="utf-8") as fh:
            yield from fh


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-lm", help="vocabulary and character model from native Meitei Mayek text")
    b.add_argument("out")
    b.add_argument("texts", nargs="+")
    c = sub.add_parser("convert", help="Bengali-script text (.parquet with a 'text' column, or .txt) to Meitei Mayek")
    c.add_argument("lm")
    c.add_argument("out")
    c.add_argument("inputs", nargs="+")
    f = sub.add_parser("filter", help="keep clean, mostly attested lines; drop duplicates")
    f.add_argument("lm")
    f.add_argument("inp")
    f.add_argument("out")
    f.add_argument("--min_attested", type=float, default=0.6)
    r = sub.add_parser("build-reverse", help="Meitei Mayek -> Bengali lexicon from a Bengali-script corpus")
    r.add_argument("lm")
    r.add_argument("out")
    r.add_argument("inputs", nargs="+")
    t = sub.add_parser("to-beng", help="Meitei Mayek text to Bengali script, one line per line")
    t.add_argument("inp")
    t.add_argument("out")
    t.add_argument("--lexicon", default=None)
    args = ap.parse_args()

    if args.cmd == "build-lm":
        lm = CharLM()
        for path in args.texts:
            for line in _texts(path):
                for w in MEITEI_WORD.findall(unicodedata.normalize("NFC", line)):
                    lm.add(w.replace("ꯢ", "ꯏ"))
        lm.save(args.out)
        print("words", sum(lm.words.values()), "types", len(lm.words))
    elif args.cmd == "convert":
        lm = CharLM.load(args.lm)
        cache: dict = {}
        stats: collections.Counter = collections.Counter()
        n = 0
        with open(args.out, "w", encoding="utf-8") as fh:
            for path in args.inputs:
                for text in _texts(path):
                    text = text.strip()
                    if text:
                        fh.write(convert_line(text, lm, cache, stats) + "\n")
                        n += 1
                print(path, n, dict(stats), flush=True)
        tot = stats["known"] + stats["novel"]
        print(f"lines {n}  word tokens {tot}  attested {stats['known'] / max(1, tot):.3f}  "
              f"unique {stats['unique'] / max(1, tot):.3f} vocab {stats['vocab'] / max(1, tot):.3f} "
              f"lm {stats['lm'] / max(1, tot):.3f}")
    elif args.cmd == "build-reverse":
        lm = CharLM.load(args.lm)
        lex = build_reverse_lexicon(itertools.chain.from_iterable(_texts(p) for p in args.inputs), lm)
        with gzip.open(args.out, "wt", encoding="utf-8") as fh:
            json.dump(lex, fh, ensure_ascii=False)
        print("entries", len(lex))
    elif args.cmd == "to-beng":
        lex = {}
        if args.lexicon:
            with gzip.open(args.lexicon, "rt", encoding="utf-8") as fh:
                lex = json.load(fh)
        with open(args.inp, encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
            for line in fin:
                fout.write(mtei_to_beng(line.rstrip("\n"), lex) + "\n")
    else:
        lm = CharLM.load(args.lm)
        seen, kept, total = set(), 0, 0
        with open(args.inp, encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
            for line in fin:
                total += 1
                good = keep_line(line, lm, args.min_attested)
                if good is None or good in seen:
                    continue
                seen.add(good)
                kept += 1
                fout.write(good + "\n")
        print(f"kept {kept} of {total} lines")


if __name__ == "__main__":
    main()
