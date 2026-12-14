"""Meetei Mayek character inventory.

Everything the frontend knows about the script lives here, so the parser and the
text audit share a single source of truth.

Unicode blocks:
  * Meetei Mayek             U+ABC0 - U+ABFF
  * Meetei Mayek Extensions  U+AAE0 - U+AAFF (historical / Sanskrit letters)

Naming: each consonant maps to a short ASCII *phone symbol*. The symbol is shared
between the Mapum (onset) letter and its Lonsum (coda) letter, because they are
the same consonant in different syllable roles. The role travels separately as a
token feature, so the model still sees the difference.
"""

from __future__ import annotations

# --- Mapum Mayek (full consonant letters, carry the inherent vowel) -------------
MAPUM: dict[str, str] = {
    "ꯀ": "K",   # KOK
    "ꯁ": "S",   # SAM
    "ꯂ": "L",   # LAI
    "ꯃ": "M",   # MIT
    "ꯄ": "P",   # PA
    "ꯅ": "N",   # NA
    "ꯆ": "CH",  # CHIL
    "ꯇ": "T",   # TIL
    "ꯈ": "KH",  # KHOU
    "ꯉ": "NG",  # NGOU
    "ꯊ": "TH",  # THOU
    "ꯋ": "W",   # WAI
    "ꯌ": "Y",   # YANG
    "ꯍ": "H",   # HUK
    "ꯐ": "PH",  # PHAM
    "ꯒ": "G",   # GOK
    "ꯓ": "JH",  # JHAM
    "ꯔ": "R",   # RAI
    "ꯕ": "B",   # BA
    "ꯖ": "J",   # JIL
    "ꯗ": "D",   # DIL
    "ꯘ": "GH",  # GHOU
    "ꯙ": "DH",  # DHOU
    "ꯚ": "BH",  # BHAM
}

# ATIYA: vowel carrier. Behaves like a consonant with an empty (null) onset.
ATIYA = "ꯑ"

# Independent vowel letters that can also act as diphthong off-glides.
LETTER_I = "ꯏ"   # MEETEI MAYEK LETTER I
LETTER_UN = "ꯎ"  # MEETEI MAYEK LETTER UN

# --- Lonsum Mayek (final consonants; explicit syllable codas) -------------------
LONSUM: dict[str, str] = {
    "ꯛ": "K",
    "ꯜ": "L",
    "ꯝ": "M",
    "ꯞ": "P",
    "ꯟ": "N",
    "ꯠ": "T",
    "ꯡ": "NG",
}
I_LONSUM = "ꯢ"  # final i (off-glide only)

# Lonsum letter -> the Mapum letter of the same consonant (used to repair typos
# where a Lonsum is followed by a vowel sign).
LONSUM_TO_MAPUM: dict[str, str] = {
    "ꯛ": "ꯀ", "ꯜ": "ꯂ", "ꯝ": "ꯃ", "ꯞ": "ꯄ", "ꯟ": "ꯅ", "ꯠ": "ꯇ", "ꯡ": "ꯉ", "ꯢ": "ꯏ",
}

# --- Cheitap Mayek (dependent vowel signs) ---------------------------------------
VOWEL_SIGNS: dict[str, str] = {
    "ꯣ": "O",   # ONAP
    "ꯤ": "I",   # INAP
    "ꯥ": "AA",  # ANAP
    "ꯦ": "E",   # YENAP
    "ꯧ": "OU",  # SOUNAP (diphthong grapheme)
    "ꯨ": "U",   # UNAP
    "ꯩ": "EI",  # CHEINAP (diphthong grapheme)
}
NUNG = "ꯪ"        # VOWEL SIGN NUNG: nasal coda /ŋ/ (written above the letter)
LUM_IYEK = "꯬"    # heavy-tone mark (rare, often misused as an abbreviation dot)
APUN_IYEK = "꯭"   # virama: kills the inherent vowel / joins conjuncts

INHERENT = "A"     # phone symbol of the inherent short vowel /ə/

# Vowel qualities that are already diphthongs and cannot take another off-glide.
DIPHTHONG_NUCLEI = {"EI", "OU"}

# --- Punctuation and digits ---------------------------------------------------------
CHEIKHEI = "꯫"       # full stop
CHEIKHAN = "꫰"       # short break
AHANG_KHUDAM = "꫱"   # question mark

MEETEI_DIGITS = {chr(0xABF0 + i): str(i) for i in range(10)}

# --- Extension block -> core block --------------------------------------------------
# Historical letters are folded into the nearest core letter so that the acoustic
# model never sees a symbol it was not trained on. Values are core-block strings.
EXTENSIONS_TO_CORE: dict[str, str] = {
    "ꫠ": "ꯑꯦ",   # LETTER E
    "ꫡ": "ꯑꯣ",   # LETTER O
    "ꫢ": "ꯆ",    # LETTER CHA
    "ꫣ": "ꯅ",    # LETTER NYA
    "ꫤ": "ꯇ",    # LETTER TTA
    "ꫥ": "ꯊ",    # LETTER TTHA
    "ꫦ": "ꯗ",    # LETTER DDA
    "ꫧ": "ꯙ",    # LETTER DDHA
    "ꫨ": "ꯅ",    # LETTER NNA
    "ꫩ": "ꯁ",    # LETTER SHA
    "ꫪ": "ꯁ",    # LETTER SSA
    "ꫫ": "ꯤ",    # VOWEL SIGN II
    "ꫬ": "ꯨ",    # VOWEL SIGN UU
    "ꫭ": "ꯥꯏ",   # VOWEL SIGN AAI
    "ꫮ": "ꯧ",    # VOWEL SIGN AU
    "ꫯ": "ꯥꯎ",   # VOWEL SIGN AAU
    "ꫵ": "ꯍ",    # VOWEL SIGN VISARGA (approximated as h)
    "꫶": APUN_IYEK,  # VIRAMA
    "ꫲ": "",      # ANJI (honorific symbol, silent)
    "ꫳ": "",      # SYLLABLE REPETITION MARK (rare; dropped)
    "ꫴ": "",      # WORD REPETITION MARK (rare; dropped)
}

# Characters that are invisible formatting and must be removed.
INVISIBLES = {"​", "‌", "‍", "⁠", "﻿", "­"}

# --- Phone symbol classes (for syllabification) --------------------------------------
LIQUIDS_GLIDES = {"R", "L", "Y", "W"}
NASALS = {"M", "N", "NG"}
SIBILANTS = {"S"}
STOPS = {"K", "KH", "G", "GH", "T", "TH", "D", "DH", "P", "PH", "B", "BH", "CH", "J", "JH"}
OBSTRUENTS = STOPS | SIBILANTS | {"H"}

CONSONANT_SYMBOLS = sorted(set(MAPUM.values()) | set(LONSUM.values()))
VOWEL_SYMBOLS = sorted(set(VOWEL_SIGNS.values()) | {INHERENT})


def is_meetei(ch: str) -> bool:
    """True for any code point in the two Meetei Mayek blocks."""
    o = ord(ch)
    return 0xABC0 <= o <= 0xABFF or 0xAAE0 <= o <= 0xAAFF


def is_word_char(ch: str) -> bool:
    """Letters and marks that can appear inside a Meetei Mayek word."""
    return (
        ch in MAPUM
        or ch in LONSUM
        or ch in VOWEL_SIGNS
        or ch in (ATIYA, LETTER_I, LETTER_UN, I_LONSUM, NUNG, LUM_IYEK, APUN_IYEK)
    )
