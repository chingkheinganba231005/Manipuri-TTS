"""Text-level normalization: punctuation, numbers, symbols, foreign characters.

The output is a list of chunks: Meitei Mayek words and prosodic break markers.
Word-internal spelling repairs happen later, in syllabify.normalize_word.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from . import charset as cs
from .numbers import expand_numbers

# Prosodic break kinds, weakest to strongest. Questions and exclamations are kept
# apart from full stops because they change sentence intonation.
BREAK_STRENGTH = {"minor": 1, "major": 2, "exclaim": 3, "question": 4}

_PUNCT_TO_BREAK = {
    cs.CHEIKHEI: "major", "।": "major", "॥": "major", ".": "major", "|": "major",
    "?": "question", cs.AHANG_KHUDAM: "question",
    "!": "exclaim",
    ",": "minor", ";": "minor", ":": "minor", cs.CHEIKHAN: "minor",
    "—": "minor", "–": "minor", "…": "minor", "(": "minor", ")": "minor",
    "[": "minor", "]": "minor", "{": "minor", "}": "minor",
}
# Characters removed without a pause.
_SILENT = set("\"“”‘’'«»`*_#~^")
# Symbols read out as words.
_SYMBOL_WORDS = {"&": " ꯑꯃꯁꯨꯡ "}


@dataclass
class Chunk:
    kind: str  # "word" or "break"
    text: str  # the word, or the break kind


@dataclass
class NormalizedText:
    chunks: list[Chunk]
    unknown: Counter = field(default_factory=Counter)

    @property
    def words(self) -> list[str]:
        return [c.text for c in self.chunks if c.kind == "word"]

    def to_string(self) -> str:
        marks = {"minor": ",", "major": "꯫", "question": "?", "exclaim": "!"}
        out = []
        for c in self.chunks:
            out.append(c.text if c.kind == "word" else marks[c.text])
        return " ".join(out)


def clean_characters(text: str) -> str:
    """Unicode cleanup that never changes what is pronounced."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if ch not in cs.INVISIBLES)
    return "".join(cs.EXTENSIONS_TO_CORE.get(ch, ch) for ch in text)


def normalize_text(text: str, final_break: bool = True) -> NormalizedText:
    """Turn raw text into Meitei words and break markers."""
    unknown: Counter = Counter()
    text = clean_characters(str(text))
    text = expand_numbers(text)
    for sym, words in _SYMBOL_WORDS.items():
        text = text.replace(sym, words)
    # A hyphen inside a word is a word boundary without a pause; a free-standing
    # dash is a short break.
    text = re.sub(r"(?<=\S)-(?=\S)", " ", text)
    text = text.replace("-", " , ")

    pieces: list[str] = []
    for ch in text:
        if ch in _PUNCT_TO_BREAK:
            pieces.append(f" \x00{_PUNCT_TO_BREAK[ch]}\x00 ")
        elif ch in _SILENT:
            continue
        else:
            pieces.append(ch)
    text = "".join(pieces)

    chunks: list[Chunk] = []
    for tok in text.split():
        if tok.startswith("\x00") and tok.endswith("\x00"):
            chunks.append(Chunk("break", tok.strip("\x00")))
            continue
        # Split a token into Meitei runs; anything else is unknown here.
        run = []
        for ch in tok:
            if cs.is_word_char(ch):
                run.append(ch)
            else:
                if run:
                    chunks.append(Chunk("word", "".join(run)))
                    run = []
                unknown[ch] += 1
        if run:
            chunks.append(Chunk("word", "".join(run)))

    # Drop "words" made only of marks (stray apun, lum used as a dot, ...).
    chunks = [c for c in chunks if c.kind == "break" or _has_letter(c.text)]
    chunks = _merge_breaks(chunks)
    if final_break and chunks and chunks[-1].kind == "word":
        chunks.append(Chunk("break", "major"))
    return NormalizedText(chunks, unknown)


def _has_letter(word: str) -> bool:
    letters = set(cs.MAPUM) | set(cs.LONSUM) | {cs.ATIYA, cs.LETTER_I, cs.LETTER_UN, cs.I_LONSUM}
    return any(ch in letters for ch in word)


def _merge_breaks(chunks: list[Chunk]) -> list[Chunk]:
    out: list[Chunk] = []
    for c in chunks:
        if c.kind == "break":
            if not out:
                continue  # no break before the first word
            if out[-1].kind == "break":
                if BREAK_STRENGTH[c.text] > BREAK_STRENGTH[out[-1].text]:
                    out[-1] = c
                continue
        out.append(c)
    return out
