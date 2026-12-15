"""Tone lexicon: word -> pitch class of each of its syllables.

Lexical tone discovery (discover.py --method lexical) gives every occurrence of a
word the class of that word, so its result is a lexicon. Stored as a lexicon
rather than as labels per utterance, it
  * labels any text the tokenizer reads, including utterances whose ids differ
    from the corpus it was made from, the validation and test sets, and new
    recordings;
  * can be read and corrected by a native speaker (tone_lexicon.tsv lists the
    same words with counts and agreement);
  * ships with the code (assets/tone_lexicon.json), so training a new model
    needs neither an aligner run nor a discovery run.

    {"format": "meiteilon-tone-lexicon", "version": 1, "k": 2, "names": ["LEVEL", "FALL"],
     "words": {"ꯃꯤꯑꯣꯏ": [1, 0], ...}, "info": {...}}

-1 marks a syllable whose class is not known (too few occurrences).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FORMAT = "meiteilon-tone-lexicon"


class ToneLexicon:
    def __init__(self, words: dict[str, list[int]], names: list[str], k: int, info: dict | None = None):
        self.words = {w: [int(x) for x in v] for w, v in words.items()}
        self.names = list(names)
        self.k = int(k)
        self.info = dict(info or {})

    def __len__(self) -> int:
        return len(self.words)

    def lookup(self, word: str, index: int) -> int:
        labels = self.words.get(word)
        return labels[index] if labels is not None and 0 <= index < len(labels) else -1

    def labels_for(self, ts) -> np.ndarray:
        """Per-syllable classes of a TokenSequence (-1 where unknown)."""
        return np.array([self.lookup(ts.words[s.word_index], s.index_in_word) for s in ts.syllables],
                        dtype=np.int64)

    def to_dict(self) -> dict:
        return {"format": FORMAT, "version": 1, "k": self.k, "names": self.names, "info": self.info,
                "words": dict(sorted(self.words.items()))}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=0, default=_plain),
                              encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "ToneLexicon":
        if d.get("format") != FORMAT:
            raise ValueError("not a tone lexicon")
        return cls(d["words"], d["names"], d["k"], d.get("info"))

    @classmethod
    def load(cls, path: str | Path) -> "ToneLexicon":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_keys(cls, key_labels: dict[tuple[str, int], int], n_syllables: dict[str, int], names: list[str],
                  k: int, info: dict | None = None) -> "ToneLexicon":
        words: dict[str, list[int]] = {}
        for (word, idx), lab in key_labels.items():
            row = words.setdefault(word, [-1] * n_syllables[word])
            if idx < len(row):
                row[idx] = int(lab)
        return cls(words, names, k, info)


def _plain(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def load_tone_labels(path: str | None) -> "dict | ToneLexicon | None":
    """tone_labels.json (labels per utterance id) or a tone lexicon."""
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("format") == FORMAT:
        return ToneLexicon.from_dict(data)
    return data.get("labels", data)
