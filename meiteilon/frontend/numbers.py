"""Number verbalization for Meitei Mayek text.

The word forms below were checked against how often each spelling appears in
Manipuri Wikipedia (Meitei Mayek). Where the corpus showed competing spellings,
the most frequent one was chosen. These forms still need a native-speaker review
before they are used in a paper; see NUMBER_WORDS_NEED_REVIEW.

Reading rules (Indian grouping): crore, lakh, thousand, hundred, then tens+units.
Numbers that are too large, and anything after a decimal point, are read digit by
digit.
"""

from __future__ import annotations

import re

from .charset import MEETEI_DIGITS

NUMBER_WORDS_NEED_REVIEW = True

ZERO = "ꯖꯤꯔꯣ"
UNITS = {1: "ꯑꯃꯥ", 2: "ꯑꯅꯤ", 3: "ꯑꯍꯨꯝ", 4: "ꯃꯔꯤ", 5: "ꯃꯉꯥ",
         6: "ꯇꯔꯨꯛ", 7: "ꯇꯔꯦꯠ", 8: "ꯅꯤꯄꯥꯟ", 9: "ꯃꯥꯄꯟ"}
# Unit forms used after a tens word (11 = ꯇꯔꯥ + ꯃꯊꯣꯏ, 14 = ꯇꯔꯥ + ꯃꯔꯤ).
UNITS_AFTER_TENS = {1: "ꯃꯊꯣꯏ", 2: "ꯅꯤꯊꯣꯏ", 3: "ꯍꯨꯝꯗꯣꯏ", 4: "ꯃꯔꯤ", 5: "ꯃꯉꯥ",
                    6: "ꯇꯔꯨꯛ", 7: "ꯇꯔꯦꯠ", 8: "ꯅꯤꯄꯥꯟ", 9: "ꯃꯥꯄꯟ"}
# Unit forms used as a multiplier inside a compound (800 = ꯆꯥ + ꯅꯤꯄꯥꯟ).
UNITS_IN_COMPOUND = {1: "ꯃꯥ", 2: "ꯅꯤ", 3: "ꯍꯨꯝ", 4: "ꯃꯔꯤ", 5: "ꯃꯉꯥ",
                     6: "ꯇꯔꯨꯛ", 7: "ꯇꯔꯦꯠ", 8: "ꯅꯤꯄꯥꯟ", 9: "ꯃꯥꯄꯟ"}
TENS = {1: "ꯇꯔꯥ", 2: "ꯀꯨꯟ", 3: "ꯀꯨꯟꯊ꯭ꯔꯥ", 4: "ꯅꯤꯐꯨ", 5: "ꯌꯥꯡꯈꯩ",
        6: "ꯍꯨꯝꯐꯨ", 7: "ꯍꯨꯝꯐꯨꯇꯔꯥ", 8: "ꯃꯔꯤꯐꯨ", 9: "ꯃꯔꯤꯐꯨꯇꯔꯥ"}
HUNDRED = "ꯆꯥ"
THOUSAND = "ꯂꯤꯁꯤꯡ"
LAKH = "ꯂꯥꯈ"
CRORE = "ꯀꯔꯣꯔ"
POINT = "ꯄꯣꯏꯟꯇ"

MAX_CARDINAL = 10**9 - 1


def _below_100(n: int) -> str:
    if n == 0:
        return ""
    if n < 10:
        return UNITS[n]
    tens, unit = divmod(n, 10)
    return TENS[tens] + (UNITS_AFTER_TENS[unit] if unit else "")


def _below_1000(n: int) -> list[str]:
    words: list[str] = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        words.append(HUNDRED + UNITS_IN_COMPOUND[hundreds])
    if rest:
        words.append(_below_100(rest))
    return words


def cardinal(n: int) -> str:
    """Read a non-negative integer as Meitei words."""
    if n < 0:
        raise ValueError("negative numbers are handled by the caller")
    if n == 0:
        return ZERO
    if n > MAX_CARDINAL:
        return digits(str(n))
    words: list[str] = []
    crore, n = divmod(n, 10**7)
    lakh, n = divmod(n, 10**5)
    thousand, n = divmod(n, 1000)
    for count, scale in ((crore, CRORE), (lakh, LAKH), (thousand, THOUSAND)):
        if count:
            words.append(scale)
            words.extend(_below_1000(count) if count >= 100 else [_below_100(count)])
    words.extend(_below_1000(n))
    return " ".join(w for w in words if w)


def digits(s: str) -> str:
    """Read a digit string one digit at a time."""
    return " ".join(ZERO if d == "0" else UNITS[int(d)] for d in s if d.isdigit())


_NUM_RE = re.compile(r"\d+(?:[,]\d{2,3})*(?:\.\d+)?")


def to_ascii_digits(text: str) -> str:
    return "".join(MEETEI_DIGITS.get(ch, ch) for ch in text)


def expand_numbers(text: str) -> str:
    """Replace every number in `text` (Meetei or ASCII digits) with words."""
    text = to_ascii_digits(text)

    def repl(m: re.Match) -> str:
        token = m.group(0).replace(",", "")
        if "." in token:
            whole, frac = token.split(".", 1)
            return f" {cardinal(int(whole))} {POINT} {digits(frac)} "
        if len(token) > 1 and token.startswith("0"):
            return f" {digits(token)} "  # phone numbers, codes
        return f" {cardinal(int(token))} "

    return _NUM_RE.sub(repl, text)
