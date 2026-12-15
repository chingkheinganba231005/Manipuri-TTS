import collections
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("beng2mtei", Path(__file__).resolve().parents[1] / "scripts" / "beng2mtei.py")
b2m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b2m)


@pytest.mark.parametrize("word, spelling", [
    ("মণিপুর", "ꯃꯅꯤꯄꯨꯔ"), ("লৈবাক", "ꯂꯩꯕꯥꯛ"), ("য়ুম", "ꯌꯨꯝ"), ("চৎলি", "ꯆꯠꯂꯤ"),
    ("শক্তি", "ꯁꯛꯇꯤ"), ("প্রথম", "ꯄ꯭ꯔꯊꯝ"), ("হায়রি", "ꯍꯥꯏꯔꯤ"), ("১৯২৪", "꯱꯹꯲꯴"),
])
def test_unambiguous_words(word, spelling):
    assert b2m.readings(word) == [spelling]


def test_bare_consonant_is_ambiguous_and_the_vocabulary_decides():
    assert set(b2m.readings("মরমদি")) == {"ꯃꯔꯃꯗꯤ", "ꯃꯔꯝꯗꯤ"}      # ma.ra.ma.di or ma.ram.di
    lm = b2m.CharLM()
    lm.add("ꯃꯔꯝꯗꯤ", 5)
    lm.add("ꯂꯩꯕꯥꯛ", 3)
    stats = collections.Counter()
    out = b2m.convert_line("মরমদি‍ লৈবাক।", lm, {}, stats)          # a stray joiner is dropped
    assert out == "ꯃꯔꯝꯗꯤ ꯂꯩꯕꯥꯛ꯫"
    assert stats["vocab"] == 1 and stats["unique"] == 1 and stats["known"] == 2


def test_lm_roundtrip_and_filter(tmp_path):
    lm = b2m.CharLM()
    for w in ["ꯑꯩ", "ꯌꯨꯝꯗ", "ꯆꯠꯂꯤ", "ꯂꯩꯕꯥꯛ"]:
        lm.add(w)
    lm.save(str(tmp_path / "lm.json.gz"))
    lm2 = b2m.CharLM.load(str(tmp_path / "lm.json.gz"))
    assert lm2.words == lm.words and abs(lm2.score("ꯆꯠꯂꯤ") - lm.score("ꯆꯠꯂꯤ")) < 1e-9
    assert b2m.keep_line("ꯑꯩ  ꯌꯨꯝꯗ ꯆꯠꯂꯤ ꯂꯩꯕꯥꯛ ꯫", lm2) == "ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ ꯂꯩꯕꯥꯛ ꯫"
    assert b2m.keep_line("ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ abc ꯂꯩꯕꯥꯛ", lm2) is None              # Latin letters left
    assert b2m.keep_line("ꯑꯩ ꯌꯨꯝꯗ ꯨꯆꯠꯂꯤ ꯂꯩꯕꯥꯛ", lm2) is None                # a broken syllable
    assert b2m.keep_line("ꯑꯩ ꯌꯨꯝꯗ", lm2) is None                              # too short
    assert b2m.keep_line("ꯑꯩ ꯀꯀꯀ ꯈꯈꯈ ꯒꯒꯒ", lm2) is None                        # mostly unattested


def test_mtei_to_beng_rules():
    mtei_to_beng = b2m.mtei_to_beng
    assert mtei_to_beng("ꯑꯃ") == "অমা"                 # final bare consonant keeps its -a
    assert mtei_to_beng("ꯊꯣꯛꯀꯗꯕ") == "থোক্কদবা"       # coda before a consonant: conjunct
    assert mtei_to_beng("ꯇ꯭ꯔꯦꯟ") == "ত্রেন"              # apun iyek: hasanta
    assert mtei_to_beng("ꯌꯥꯝꯅ ꯐꯖꯩ꯫") == "য়াম্না ফজৈ।"
    assert mtei_to_beng("ꯑꯣꯏꯕ ꯱꯲") == "ওইবা ১২"


def test_mtei_to_beng_prefers_lexicon():
    mtei_to_beng = b2m.mtei_to_beng
    assert mtei_to_beng("ꯃꯅꯤꯄꯨꯔ ꯑꯃ", {"ꯃꯅꯤꯄꯨꯔ": "মণিপুর"}) == "মণিপুর অমা"


def test_build_reverse_lexicon_keeps_most_frequent_source():
    CharLM, build_reverse_lexicon = b2m.CharLM, b2m.build_reverse_lexicon
    lm = CharLM()
    for w in ["ꯃꯅꯤꯄꯨꯔ"] * 3:
        lm.add(w)
    lex = build_reverse_lexicon(["মণিপুর মণিপুর মনিপুর", "মণিপুর"], lm, min_count=1)
    assert lex["ꯃꯅꯤꯄꯨꯔ"] == "মণিপুর"
