"""Scoring for the ASR intelligibility check (meiteilon.asr); the recognizer itself is not loaded."""
import numpy as np

from meiteilon.asr import asr_words, edit_distance, error_counts, pooled, resample


def test_words_drop_punctuation_and_fold_the_i_coda():
    assert asr_words("ꯃꯤꯑꯣꯢꯕꯅ ꯉꯥꯡꯅꯔꯤꯕ, ꯑꯃꯅꯤ꯫") == ["ꯃꯤꯑꯣꯏꯕꯅ", "ꯉꯥꯡꯅꯔꯤꯕ", "ꯑꯃꯅꯤ"]


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a"]) == 1
    assert edit_distance(["a", "b"], ["a", "b"]) == 0


def test_error_counts_ignore_spacing_for_characters():
    c = error_counts("ꯀꯥꯡꯂꯨꯞ ꯁꯨꯅ ꯂꯩꯕ꯫", "ꯀꯥꯡꯂꯨꯞꯁꯨꯅ ꯂꯩꯕ")
    assert c["char_errors"] == 0 and c["chars"] == len("ꯀꯥꯡꯂꯨꯞꯁꯨꯅꯂꯩꯕ")
    assert c["words"] == 3 and c["word_errors"] == 2  # one substitution, one deletion


def test_pooled_rates_weight_by_length():
    p = pooled([{"char_errors": 1, "chars": 10, "word_errors": 1, "words": 2},
                {"char_errors": 0, "chars": 30, "word_errors": 0, "words": 6}])
    assert abs(p["cer"] - 1 / 40) < 1e-9 and abs(p["wer"] - 1 / 8) < 1e-9 and p["n_utts"] == 2


def test_resample_to_16k():
    t = np.arange(24000) / 24000
    y = resample(np.sin(2 * np.pi * 440 * t), 24000)
    assert y.dtype == np.float32 and len(y) == 16000
    assert abs(np.abs(y).max() - 1.0) < 0.05
