import numpy as np
import pytest

from meiteilon.frontend.normalize import normalize_text
from meiteilon.frontend.numbers import cardinal, expand_numbers
from meiteilon.frontend.syllabify import normalize_word, syllabify_word
from meiteilon.frontend.tokenizer import (
    BOS, EOS, PAD, R_CODA, R_GLIDE, R_NUCLEUS, R_ONSET, UNK, WB, Tokenizer,
)


def parse(word):
    """Compact view: onset.nucleus(+glide).coda per syllable."""
    out = []
    for s in syllabify_word(word):
        nuc = s.nucleus + (f"+{s.glide}" if s.glide else "")
        out.append(f"{'+'.join(s.onset) or '0'}.{nuc}.{'+'.join(s.coda) or '0'}")
    return " | ".join(out)


@pytest.mark.parametrize("word,expected", [
    # bare Mapum carries the inherent vowel
    ("ꯀ", "K.A.0"),
    ("ꯀꯥ", "K.AA.0"),
    ("ꯀꯪ", "K.A.NG"),
    ("ꯀꯥꯡ", "K.AA.NG"),
    ("ꯀꯛ", "K.A.K"),
    # diphthong graphemes
    ("ꯂꯩ", "L.EI.0"),
    ("ꯀꯧ", "K.OU.0"),
    # off-glides written with ꯏ / ꯎ / ꯢ
    ("ꯂꯥꯏ", "L.AA+I.0"),
    ("ꯀꯥꯎ", "K.AA+U.0"),
    ("ꯍꯨꯏ", "H.U+I.0"),
    ("ꯂꯝꯍꯨꯢ", "L.A.M | H.U+I.0"),
    ("ꯑꯏ", "0.A+I.0"),
    ("ꯎꯏ", "0.U+I.0"),
    ("ꯂꯥꯏꯟ", "L.AA+I.N"),       # off-glide plus coda (loanword "line")
    ("ꯕꯣꯏꯡ", "B.O+I.NG"),
    ("ꯃꯥꯎꯟꯠ", "M.AA+U.N+T"),
    # after a diphthong or an off-glide, ꯏ starts a new syllable
    ("ꯀꯧꯏ", "K.OU.0 | 0.I.0"),
    ("ꯌꯥꯎꯏ", "Y.AA+U.0 | 0.I.0"),
    # independent vowels
    ("ꯏꯕ", "0.I.0 | B.A.0"),
    ("ꯑꯃꯥ", "0.A.0 | M.AA.0"),
    ("ꯑꯣ", "0.O.0"),
    ("ꯏꯪꯂꯤꯁ", "0.I.NG | L.I.0 | S.A.0"),
    # Lonsum stays a coda; the next syllable starts with the vowel
    ("ꯄꯥꯡꯏ", "P.AA.NG | 0.I.0"),
    ("ꯐꯪꯏ", "PH.A.NG | 0.I.0"),
    ("ꯊꯣꯛꯔꯕ", "TH.O.K | R.A.0 | B.A.0"),
    ("ꯃꯇꯨꯡꯏꯟꯅ", "M.A.0 | T.U.NG | 0.I.N | N.A.0"),
    # bare Mapum + ꯏ: the letter supplies the vowel (pang.tho.ki)
    ("ꯄꯥꯡꯊꯣꯀꯏ", "P.AA.NG | TH.O.0 | K.I.0"),
    ("ꯈꯉꯏ", "KH.A.0 | NG.I.0"),
    # Apun Iyek clusters
    ("ꯗ꯭ꯔꯥ", "D+R.AA.0"),
    ("ꯁ꯭ꯇꯦꯠ", "S+T.E.T"),
    ("ꯁ꯭ꯠꯔꯤꯠ", "S+T+R.I.T"),
    ("ꯃꯉ꯭ꯒꯜ", "M.A.NG | G.A.L"),
    ("ꯑꯃ꯭ꯔ꯭ꯏꯠ", "0.A.M | R.I.T"),
    ("ꯄ꯭ꯔ꯭ꯏꯊꯤꯕꯤ", "P+R.I.0 | TH.I.0 | B.I.0"),
    ("ꯁꯪꯁ꯭ꯀ꯭ꯔ꯭ꯏꯠ", "S.A.NG+S | K+R.I.T"),
    # spelling repairs
    ("ꯃꯦꯏꯇꯦꯏ", "M.EI.0 | T.EI.0"),   # ꯦꯏ -> ꯩ
    ("ꯇꯥꯛꯥ", "T.AA.0 | K.AA.0"),      # Lonsum before a vowel sign
    ("ꯕꯦꯡ꯭ꯒꯂꯣꯔ", "B.E.NG | G.A.0 | L.O.0 | R.A.0"),  # apun after Lonsum dropped
])
def test_syllabify(word, expected):
    assert parse(word) == expected


def test_surfaces_partition_the_word():
    for word in ["ꯃꯅꯤꯄꯨꯔ", "ꯄ꯭ꯔ꯭ꯏꯊꯤꯕꯤ", "ꯃꯇꯨꯡꯏꯟꯅ", "ꯁꯪꯁ꯭ꯀ꯭ꯔ꯭ꯏꯠ", "ꯂꯥ꯬ꯏꯃꯤꯡ"]:
        w = normalize_word(word)
        assert "".join(s.surface for s in syllabify_word(word)) == w


def test_lum_iyek_marks_its_syllable():
    syls = syllabify_word("ꯂꯥ꯬ꯏꯃꯤꯡ")
    assert [s.tone_mark for s in syls] == [True, False]
    syls = syllabify_word("ꯂ꯬ꯦꯞꯈꯂꯦ")  # misplaced between consonant and vowel sign
    assert syls[0].tone_mark and not syls[1].tone_mark


def test_normalize_word_is_idempotent():
    for w in ["ꯃꯦꯏꯇꯦꯏ", "ꯇꯥꯛꯥ", "ꯕꯦꯡ꯭ꯒꯂꯣꯔ", "ꯀꯥꯥ", "꯭ꯀ", "ꯁ꯭ꯨ"]:
        once = normalize_word(w)
        assert normalize_word(once) == once


def test_numbers():
    assert cardinal(1) == "ꯑꯃꯥ"
    assert cardinal(10) == "ꯇꯔꯥ"
    assert cardinal(14) == "ꯇꯔꯥꯃꯔꯤ"
    assert cardinal(21) == "ꯀꯨꯟꯃꯊꯣꯏ"
    assert cardinal(800) == "ꯆꯥꯅꯤꯄꯥꯟ"
    assert cardinal(3000) == "ꯂꯤꯁꯤꯡ ꯑꯍꯨꯝ"
    assert cardinal(0) == "ꯖꯤꯔꯣ"
    # Meetei digits and ASCII digits read the same
    assert expand_numbers("꯲꯰").strip() == expand_numbers("20").strip() == "ꯀꯨꯟ"
    assert "ꯄꯣꯏꯟꯇ" in expand_numbers("3.5")


def test_normalize_text_breaks():
    n = normalize_text("ꯑꯩ ꯂꯥꯛꯀꯅꯤ, ꯅꯪ ꯂꯥꯛꯀꯗ꯭ꯔꯥ?")
    kinds = [(c.kind, c.text if c.kind == "break" else "") for c in n.chunks]
    assert kinds == [("word", ""), ("word", ""), ("break", "minor"),
                     ("word", ""), ("word", ""), ("break", "question")]
    # a final break is added when the text has none
    assert normalize_text("ꯑꯩ").chunks[-1].text == "major"
    # Latin letters are reported, not spoken
    n = normalize_text("ꯃꯅꯤꯄꯨꯔ ISO ꯂꯝ")
    assert n.words == ["ꯃꯅꯤꯄꯨꯔ", "ꯂꯝ"] and n.unknown["I"] == 1


def test_tokenizer_parser_mode():
    tok = Tokenizer("parser")
    ts = tok("ꯂꯥꯏ ꯀꯧꯏ꯫")
    assert ts.sym[0] == BOS and ts.sym[-1] == EOS
    assert WB in ts.sym.tolist()
    assert PAD not in ts.sym.tolist() and UNK not in ts.sym.tolist()
    assert ts.n_syllables == 3  # lai | kou | i
    # every syllable has exactly one nucleus
    for k in range(ts.n_syllables):
        roles = ts.role[ts.syl_idx == k]
        assert (roles == R_NUCLEUS).sum() == 1
    assert ts.syllables[-1].phrase_final
    # roles for "ꯂꯥꯏ": onset, nucleus, glide
    first = ts.role[ts.syl_idx == 0].tolist()
    assert first == [R_ONSET, R_NUCLEUS, R_GLIDE]
    assert R_CODA not in first


def test_tokenizer_char_mode_has_no_syllables():
    ts = Tokenizer("char")("ꯂꯥꯏ ꯀꯧꯏ꯫")
    assert ts.n_syllables == 0 and (ts.syl_idx == -1).all()
    assert UNK not in ts.sym.tolist()


def test_feature_arrays_are_aligned():
    ts = Tokenizer("parser")("ꯃꯅꯤꯄꯨꯔꯗꯥ ꯌꯨꯃꯁꯤꯡ ꯂꯩ꯫")
    lens = {len(v) for v in ts.as_dict().values()}
    assert len(lens) == 1
    assert ts.syl_idx.max() == ts.n_syllables - 1
    # syllable indices increase monotonically
    s = ts.syl_idx[ts.syl_idx >= 0]
    assert (np.diff(s) >= 0).all()


def test_lum_after_a_dead_consonant_marks_the_next_vowel():
    # A lum written after a consonant with apun (or before ꯏ/ꯎ) is kept for the next vowel; this
    # used to raise a TypeError when that vowel came with its own (misplaced) lum flag.
    syls = syllabify_word("ꯀ꯭꯬ꯀ")
    assert [s.tone_mark for s in syls] == [True]
    assert syllabify_word("ꯀ꯬ꯏꯀ")[0].tone_mark
