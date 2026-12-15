"""Token sequences for the acoustic model.

Two input representations share one interface so that ablations are fair:

  * "parser" (default): one token per sound unit from the syllable parser
    (onset consonant, nucleus, off-glide, coda). Each token carries factorized
    features: symbol, role, the syllable's position in its word, and the Lum
    Iyek tone mark. No zero-duration marker tokens such as <SYL_END> are used:
    syllable membership is a side channel (syl_idx), not a token.
  * "char" (ablation A): one token per Meitei Mayek character.

Both modes use the same specials: <bos>, <eos>, <wb> (word boundary, which can
absorb short pauses between words) and four break tokens for punctuation.

Vocabularies are fixed by the script, not learned from data, so a checkpoint
never depends on a vocabulary file.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import charset as cs
from .normalize import NormalizedText, normalize_text
from .syllabify import Syllable, normalize_word, syllabify_word

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", "<wb>", "<minor>", "<major>", "<question>", "<exclaim>"]
PAD, UNK, BOS, EOS, WB = 0, 1, 2, 3, 4
BREAK_IDS = {"minor": 5, "major": 6, "question": 7, "exclaim": 8}

PARSER_SYMBOLS = SPECIALS + cs.CONSONANT_SYMBOLS + cs.VOWEL_SYMBOLS
_CHAR_INVENTORY = sorted(
    set(cs.MAPUM) | set(cs.LONSUM) | set(cs.VOWEL_SIGNS)
    | {cs.ATIYA, cs.LETTER_I, cs.LETTER_UN, cs.I_LONSUM, cs.NUNG, cs.LUM_IYEK, cs.APUN_IYEK}
)
CHAR_SYMBOLS = SPECIALS + _CHAR_INVENTORY

ROLES = ["<pad>", "special", "break", "onset", "onset_cluster", "nucleus", "glide", "coda", "char"]
R_PAD, R_SPECIAL, R_BREAK, R_ONSET, R_ONSET_CL, R_NUCLEUS, R_GLIDE, R_CODA, R_CHAR = range(len(ROLES))
RHYME_ROLES = (R_NUCLEUS, R_GLIDE, R_CODA)

# Position of a syllable inside its word.
SYLPOS = ["none", "single", "initial", "medial", "final"]


def _sylpos(index: int, n: int) -> int:
    if n == 1:
        return 1
    if index == 0:
        return 2
    if index == n - 1:
        return 4
    return 3


@dataclass
class SyllableInfo:
    """Per-syllable metadata, used by tone discovery and diagnostics."""
    surface: str
    word_index: int
    index_in_word: int
    n_in_word: int
    rhyme: list[str]
    tone_mark: bool
    phrase_final: bool = False  # last syllable before a break
    onset: list[str] = field(default_factory=list)


@dataclass
class TokenSequence:
    sym: np.ndarray        # [N] symbol ids
    role: np.ndarray       # [N] role ids
    sylpos: np.ndarray     # [N] syllable position in word
    tone_mark: np.ndarray  # [N] 0/1
    syl_idx: np.ndarray    # [N] syllable index, -1 for non-syllable tokens
    word_idx: np.ndarray   # [N] word index, -1 for specials/breaks
    syllables: list[SyllableInfo] = field(default_factory=list)
    words: list[str] = field(default_factory=list)
    normalized: NormalizedText | None = None

    def __len__(self) -> int:
        return len(self.sym)

    @property
    def n_syllables(self) -> int:
        return len(self.syllables)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in ("sym", "role", "sylpos", "tone_mark", "syl_idx", "word_idx")}


class Tokenizer:
    def __init__(self, mode: str = "parser"):
        if mode not in ("parser", "char"):
            raise ValueError(f"unknown tokenizer mode {mode!r}")
        self.mode = mode
        self.symbols = PARSER_SYMBOLS if mode == "parser" else CHAR_SYMBOLS
        self.sym_to_id = {s: i for i, s in enumerate(self.symbols)}

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_roles(self) -> int:
        return len(ROLES)

    def id(self, sym: str) -> int:
        return self.sym_to_id.get(sym, UNK)

    def __call__(self, text: str | NormalizedText) -> TokenSequence:
        norm = text if isinstance(text, NormalizedText) else normalize_text(text)
        rows: list[tuple[int, int, int, int, int, int]] = [(BOS, R_SPECIAL, 0, 0, -1, -1)]
        syllables: list[SyllableInfo] = []
        words: list[str] = []
        chunks = norm.chunks
        for ci, chunk in enumerate(chunks):
            if chunk.kind == "break":
                rows.append((BREAK_IDS[chunk.text], R_BREAK, 0, 0, -1, -1))
                if syllables:
                    syllables[-1].phrase_final = True
                continue
            wi = len(words)
            word = normalize_word(chunk.text)
            words.append(word)
            if ci > 0 and chunks[ci - 1].kind == "word":
                rows.append((WB, R_SPECIAL, 0, 0, -1, -1))
            if self.mode == "parser":
                self._add_word_parser(word, wi, rows, syllables)
            else:
                self._add_word_char(word, wi, rows, syllables)
        if syllables:
            syllables[-1].phrase_final = True
        rows.append((EOS, R_SPECIAL, 0, 0, -1, -1))
        arr = np.asarray(rows, dtype=np.int64)
        return TokenSequence(
            sym=arr[:, 0], role=arr[:, 1], sylpos=arr[:, 2], tone_mark=arr[:, 3],
            syl_idx=arr[:, 4], word_idx=arr[:, 5],
            syllables=syllables, words=words, normalized=norm,
        )

    def _add_word_parser(self, word: str, wi: int, rows: list, syllables: list[SyllableInfo]) -> None:
        syls: list[Syllable] = syllabify_word(word)
        for si, s in enumerate(syls):
            k = len(syllables)
            pos = _sylpos(si, len(syls))
            tm = int(s.tone_mark)
            for oi, c in enumerate(s.onset):
                rows.append((self.id(c), R_ONSET if oi == 0 else R_ONSET_CL, pos, tm, k, wi))
            rows.append((self.id(s.nucleus), R_NUCLEUS, pos, tm, k, wi))
            if s.glide:
                rows.append((self.id(s.glide), R_GLIDE, pos, tm, k, wi))
            for c in s.coda:
                rows.append((self.id(c), R_CODA, pos, tm, k, wi))
            syllables.append(SyllableInfo(s.surface, wi, si, len(syls), s.rhyme, s.tone_mark, onset=list(s.onset)))

    def _add_word_char(self, word: str, wi: int, rows: list, syllables: list[SyllableInfo]) -> None:
        # The character model has no syllable structure; syl_idx stays -1 so the
        # prosody module is never used with it.
        for ch in word:
            rows.append((self.id(ch), R_CHAR, 0, 0, -1, wi))
