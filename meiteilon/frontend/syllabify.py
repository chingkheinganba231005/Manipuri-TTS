"""Script-native syllable parser for Meitei Mayek.

Pipeline for one word:

  1. normalize_word  - repair common spelling noise (stray apun, Lonsum used
                       before a vowel sign, doubled vowel signs, ꯦꯏ -> ꯩ).
  2. word_to_phones  - read letters left to right into consonant and vowel
                       units, deciding where the inherent vowel is spoken.
  3. syllabify_word  - group the units into syllables (onset, nucleus,
                       off-glide, coda) using the explicit cues of the script.

Rules (each was checked against real Manipuri Wikipedia text):

  * A Mapum letter is an onset. With no vowel sign it carries the inherent
    vowel /ə/ ("A"), unless Apun Iyek follows it (conjunct or dead consonant)
    or the letter ꯏ/ꯎ follows it directly (ꯄꯥꯡꯊꯣꯀꯏ = pang.tho.ki).
  * ꯑ (Atiya) is a vowel carrier: an empty onset.
  * Lonsum letters and ꯪ are always codas. They never move into the next
    onset: ꯊꯣꯛꯔꯕ = thok.ra.ba, ꯃꯇꯨꯡꯏꯟꯅ = ma.tung.in.na.
  * ꯏ, ꯎ and ꯢ right after a monophthong are off-glides (ꯂꯥꯏ = lai,
    ꯍꯨꯏ = hui, ꯀꯥꯎ = kau, ꯂꯥꯏꯟ = lain). After a diphthong (ꯧ, ꯩ) or an
    existing off-glide they start a new syllable (ꯀꯧꯏ = kou.i, ꯌꯥꯎꯏ = yau.i).
  * Consonants between two vowels: the last one (plus a preceding consonant if
    the pair is a valid cluster: any consonant + y/w, or a stop, affricate or
    s + r/l) is the onset of the next syllable; the rest are codas of the previous one
    (ꯃꯉ꯭ꯒꯜ = mang.gal, ꯑꯃ꯭ꯔ꯭ꯏꯠ = am.rit). Word-initial clusters are onsets
    (ꯁ꯭ꯇꯦꯠ = stet).
  * Lum Iyek (꯬) marks the syllable it belongs to with tone_mark=True.

Pronunciation details that spelling does not show (for example the silent
final inherent vowel in ꯃꯅꯤꯄꯨꯔ, "Manipur") are left to the acoustic model:
the inherent vowel stays as its own token, so the aligner can give it almost
no time when it is not spoken.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import charset as cs


@dataclass
class Phone:
    sym: str
    is_vowel: bool
    start: int
    end: int
    dead: bool = False        # consonant that carries no vowel of its own
    lonsum: bool = False      # explicit coda letter (Lonsum or ꯪ)
    glide_cand: bool = False  # vowel written with ꯏ / ꯎ / ꯢ
    glide_only: bool = False  # written with ꯢ
    tone_mark: bool = False


@dataclass
class Syllable:
    onset: list[str]
    nucleus: str
    glide: str | None
    coda: list[str]
    surface: str
    tone_mark: bool = False
    epenthetic: bool = False  # nucleus added because the word had no vowel
    word_index: int = 0
    index_in_word: int = 0
    n_in_word: int = 1

    @property
    def rhyme(self) -> list[str]:
        return [self.nucleus] + ([self.glide] if self.glide else []) + list(self.coda)

    def describe(self) -> str:
        on = "+".join(self.onset) or "∅"
        gl = f"+{self.glide}" if self.glide else ""
        co = "+".join(self.coda) or "∅"
        mark = " [lum]" if self.tone_mark else ""
        return f"{self.surface}: onset={on} nucleus={self.nucleus}{gl} coda={co}{mark}"


# ---------------------------------------------------------------------------------
# 1. Spelling repairs
# ---------------------------------------------------------------------------------

def normalize_word(word: str) -> str:
    chars = list(word)
    out: list[str] = []
    n = len(chars)
    for i, ch in enumerate(chars):
        nxt = chars[i + 1] if i + 1 < n else None
        prev = out[-1] if out else None
        # Lonsum followed by a vowel sign was meant to be the Mapum letter.
        if ch in cs.LONSUM_TO_MAPUM and nxt in cs.VOWEL_SIGNS:
            out.append(cs.LONSUM_TO_MAPUM[ch])
            continue
        if ch == cs.APUN_IYEK:
            # Apun only means something right after a Mapum letter, and not
            # right before a vowel sign.
            if prev not in cs.MAPUM or nxt in cs.VOWEL_SIGNS or nxt == cs.APUN_IYEK:
                continue
        if ch in cs.VOWEL_SIGNS and prev == ch:
            continue  # doubled vowel sign
        if ch == cs.NUNG and prev == cs.NUNG:
            continue
        # ꯦ + ꯏ/ꯢ is an alternative spelling of ꯩ (ꯃꯦꯏꯇꯦꯏ = ꯃꯩꯇꯩ).
        if ch in (cs.LETTER_I, cs.I_LONSUM) and prev == "ꯦ" and nxt not in cs.VOWEL_SIGNS:
            out[-1] = "ꯩ"
            continue
        out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------------
# 2. Letters -> phones
# ---------------------------------------------------------------------------------

def word_to_phones(word: str) -> list[Phone]:
    phones: list[Phone] = []
    pending_lum = False
    chars = list(word)
    n = len(chars)
    i = 0

    def add_vowel(sym: str, start: int, end: int, tone_mark: bool = False, **kw) -> None:
        nonlocal pending_lum
        phones.append(Phone(sym, True, start, end, tone_mark=pending_lum or tone_mark, **kw))
        pending_lum = False

    while i < n:
        ch = chars[i]
        if ch in cs.MAPUM or ch == cs.ATIYA:
            base = None if ch == cs.ATIYA else cs.MAPUM[ch]
            j = i + 1
            lum = False
            while j < n and chars[j] == cs.LUM_IYEK:  # misplaced lum before a vowel sign
                lum = True
                j += 1
            nxt = chars[j] if j < n else None
            if nxt in cs.VOWEL_SIGNS:
                if base:
                    phones.append(Phone(base, False, i, i + 1))
                add_vowel(cs.VOWEL_SIGNS[nxt], j, j + 1, tone_mark=lum)
                i = j + 1
                continue
            if nxt == cs.APUN_IYEK and base:
                phones.append(Phone(base, False, i, j + 1, dead=True))
                pending_lum = pending_lum or lum
                i = j + 1
                continue
            if nxt in (cs.LETTER_I, cs.LETTER_UN) and base:
                # The following letter supplies this consonant's vowel.
                phones.append(Phone(base, False, i, j, dead=True))
                pending_lum = pending_lum or lum
                i = j
                continue
            if base:
                phones.append(Phone(base, False, i, i + 1))
            add_vowel(cs.INHERENT, i if base is None else i + 1, j, tone_mark=lum)
            i = j
            continue
        if ch in cs.LONSUM:
            phones.append(Phone(cs.LONSUM[ch], False, i, i + 1, dead=True, lonsum=True))
        elif ch == cs.NUNG:
            phones.append(Phone("NG", False, i, i + 1, dead=True, lonsum=True))
        elif ch == cs.LETTER_I:
            add_vowel("I", i, i + 1, glide_cand=True)
        elif ch == cs.LETTER_UN:
            add_vowel("U", i, i + 1, glide_cand=True)
        elif ch == cs.I_LONSUM:
            add_vowel("I", i, i + 1, glide_cand=True, glide_only=True)
        elif ch in cs.VOWEL_SIGNS:
            add_vowel(cs.VOWEL_SIGNS[ch], i, i + 1)  # vowel sign with no base letter
        elif ch == cs.LUM_IYEK:
            # Lum is written after the syllable it marks.
            last_v = next((p for p in reversed(phones) if p.is_vowel), None)
            if last_v is not None:
                last_v.tone_mark = True
            else:
                pending_lum = True
        # Anything else (stray apun) is ignored.
        i += 1
    return phones


# ---------------------------------------------------------------------------------
# 3. Phones -> syllables
# ---------------------------------------------------------------------------------

def _can_take_glide(nucleus: str, glide: str) -> bool:
    return nucleus not in cs.DIPHTHONG_NUCLEI and nucleus != glide


def _valid_medial_onset(c1: str, c2: str) -> bool:
    if c1 == c2:
        return False
    if c2 in {"Y", "W"}:
        return True
    return c2 in {"R", "L"} and c1 in cs.OBSTRUENTS and c1 != "H"


def _split_cluster(run: list[Phone]) -> tuple[list[Phone], list[Phone]]:
    """Split consonants between two vowels into (coda, onset)."""
    if not run:
        return [], []
    take = 0
    if not run[-1].lonsum:
        take = 1
        if len(run) >= 2 and not run[-2].lonsum and _valid_medial_onset(run[-2].sym, run[-1].sym):
            take = 2
    return run[: len(run) - take], run[len(run) - take:]


@dataclass
class _Group:
    nucleus: int
    glide: int | None = None
    onset: list[Phone] = field(default_factory=list)
    coda: list[Phone] = field(default_factory=list)


def syllabify_phones(phones: list[Phone], word: str) -> list[Syllable]:
    groups: list[_Group] = []
    for k, p in enumerate(phones):
        if not p.is_vowel:
            continue
        prev = phones[k - 1] if k > 0 else None
        if (
            p.glide_cand and prev is not None and prev.is_vowel and groups
            and groups[-1].nucleus == k - 1 and groups[-1].glide is None
            and _can_take_glide(prev.sym, p.sym)
        ):
            groups[-1].glide = k
        else:
            groups.append(_Group(nucleus=k))

    if not groups:
        # Only dead consonants (abbreviations, stray letters): make it speakable.
        if not phones:
            return []
        start, end = phones[0].start, phones[-1].end
        return [Syllable([p.sym for p in phones], cs.INHERENT, None, [], word[start:end], epenthetic=True)]

    # Consonants before the first vowel: onset of the first syllable.
    first = groups[0].nucleus
    groups[0].onset = phones[:first]
    for g, nxt in zip(groups, groups[1:]):
        end = g.glide if g.glide is not None else g.nucleus
        run = phones[end + 1: nxt.nucleus]
        g.coda, nxt.onset = _split_cluster(run)
    last = groups[-1]
    last_end = last.glide if last.glide is not None else last.nucleus
    last.coda = phones[last_end + 1:]

    # Surfaces partition the word: each syllable runs from its first character
    # to the first character of the next syllable.
    starts = []
    for g in groups:
        members = g.onset + [phones[g.nucleus]] + ([phones[g.glide]] if g.glide is not None else []) + g.coda
        starts.append(min(p.start for p in members))
    starts[0] = 0
    bounds = starts + [len(word)]

    syllables: list[Syllable] = []
    for gi, g in enumerate(groups):
        nuc = phones[g.nucleus]
        gl = phones[g.glide] if g.glide is not None else None
        syllables.append(Syllable(
            onset=[p.sym for p in g.onset],
            nucleus=nuc.sym,
            glide=gl.sym if gl else None,
            coda=[p.sym for p in g.coda],
            surface=word[bounds[gi]:bounds[gi + 1]],
            tone_mark=nuc.tone_mark or bool(gl and gl.tone_mark),
        ))
    return syllables


def syllabify_word(word: str) -> list[Syllable]:
    word = normalize_word(word)
    return syllabify_phones(word_to_phones(word), word)


def syllabify_words(words: list[str]) -> list[Syllable]:
    """Syllabify a list of words, filling in word positions."""
    out: list[Syllable] = []
    for wi, w in enumerate(words):
        syls = syllabify_word(w)
        for si, s in enumerate(syls):
            s.word_index = wi
            s.index_in_word = si
            s.n_in_word = len(syls)
        out.extend(syls)
    return out
