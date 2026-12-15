import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("silent_vowels", Path(__file__).resolve().parents[1] / "scripts" / "silent_vowels.py")
sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sv)


@pytest.mark.parametrize("word, expected", [
    ("ꯃꯅꯤꯄꯨꯔ", [("ꯃ", "medial", "word start"), ("ꯔ", "final", "consonant + vowel sign")]),
    ("ꯄ꯭ꯔꯙꯥꯟ", [("ꯔ", "medial", "Apun cluster")]),
    ("ꯔꯃꯟꯅ", [("ꯔ", "medial", "word start"), ("ꯅ", "final", "Lonsum coda")]),
    ("ꯑꯣꯏꯔꯕ", [("ꯔ", "medial", "vowel"), ("ꯕ", "final", "bare consonant")]),
    ("ꯁꯔꯀꯥꯔꯅ", [("ꯁ", "medial", "word start"), ("ꯔ", "medial", "bare consonant"),
                ("ꯔ", "medial", "consonant + vowel sign"), ("ꯅ", "final", "bare consonant")]),
    ("ꯑꯦꯛꯁꯄ꯭ꯔꯦꯁ", [("ꯁ", "medial", "Lonsum coda"), ("ꯁ", "final", "consonant + vowel sign")]),
    ("ꯂꯩꯕꯥꯛ", []),                     # every consonant has a vowel sign or is a coda
])
def test_open_inherent_vowels(word, expected):
    got = [(c, pos, before) for _, c, pos, before in sv.open_inherent_vowels(word)]
    assert got == expected


def test_detail_names_the_vowel_before_the_consonant():
    assert [b for *_, b in sv.open_inherent_vowels("ꯂꯩꯔꯕ", detail=True)] == ["consonant + vowel sign ꯩ", "bare consonant"]
    assert [b for *_, b in sv.open_inherent_vowels("ꯑꯣꯏꯔꯕ", detail=True)] == ["vowel ꯏ", "bare consonant"]
