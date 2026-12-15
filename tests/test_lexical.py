import numpy as np

from meiteilon.tone.lexical import (cohen_kappa, context_residuals, discover_lexical, onset_class,
                                    variance_components)


def _table(lexical: bool, seed: int = 0, n_words: int = 150, axis: int = 1):
    """Syllables of repeated words: a hidden class per word (level or falling slope), an onset
    effect on height, and token noise larger than the class difference."""
    rng = np.random.default_rng(seed)
    hidden = rng.integers(0, 2, n_words)
    keys, cls, onset = [], [], []
    for w in range(n_words):
        for _ in range(rng.integers(4, 16)):
            keys.append((f"w{w}", 0))
            cls.append(hidden[w] if lexical else rng.integers(0, 2))
            onset.append(["K", "N", ""][w % 3])
    cls, onset = np.array(cls), np.array(onset)
    n = len(keys)
    feats = rng.normal(0, 1.5, (n, 4))
    feats[:, axis] += np.where(cls == 1, -2.0, 0.0)                    # slope (or height) of the class
    feats[:, 0] += np.where(onset == "K", 1.0, 0.0)                     # onset effect on height
    factors = {"onset": np.array([onset_class(o) for o in onset]), "speaker": rng.choice(["M", "F"], n)}
    return feats, keys, factors, hidden


def test_onset_class():
    assert [onset_class(o) for o in ("K", "KH", "B", "N", "", "P+R", "H")] == \
        ["voiceless", "aspirated", "voiced", "sonorant", "none", "cluster", "h"]


def test_context_residuals_remove_main_effects():
    feats, keys, factors, _ = _table(True)
    resid, r2 = context_residuals(feats, factors)
    k = factors["onset"] == "voiceless"
    assert abs(resid[k, 0].mean() - resid[~k, 0].mean()) < 1e-6 and r2[0] > 0.05


def test_variance_components_find_word_effects():
    feats, keys, factors, _ = _table(True)
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    groups = {k: np.array(v) for k, v in groups.items()}
    within, between = variance_components(groups, feats)
    assert between[1] > 0.5 and between[2] < 0.1          # slope varies between words, curvature does not


def test_lexical_classes_are_found_and_checked():
    feats, keys, factors, hidden = _table(True)
    fit = np.ones(len(keys), dtype=bool)
    out = discover_lexical(feats, fit, keys, factors, ks=[2], min_count=4, reps=4)
    ch = out["chosen"]
    assert "slope" in ch["features"] and ch["kappa"] > 0.5 and abs(ch["shuffled"]) < 0.15
    lab = np.array([out["key_labels"][(f"w{w}", 0)] for w in range(len(hidden))])
    assert (lab == hidden).mean() > 0.9                    # FALL (label 1) is the falling class
    assert out["names"] == ["LEVEL", "FALL"]
    fall = out["classes"][1]["mean_features"]["slope"]
    assert fall < out["classes"][0]["mean_features"]["slope"]


def test_no_lexical_classes_without_word_effects():
    feats, keys, factors, _ = _table(False)
    out = discover_lexical(feats, np.ones(len(keys), dtype=bool), keys, factors, ks=[2], min_count=4, reps=4)
    assert out["chosen"]["kappa"] < 0.2


def test_cohen_kappa():
    a = np.array([0, 0, 1, 1])
    assert cohen_kappa(a, a, 2) == 1.0 and cohen_kappa(a, 1 - a, 2) == -1.0


def test_classes_named_after_what_separates_them():
    feats, keys, factors, hidden = _table(True, axis=0)        # classes differ in height
    out = discover_lexical(feats, np.ones(len(keys), dtype=bool), keys, factors, ks=[2], min_count=4, reps=2)
    assert out["names"] == ["LEVEL", "FALL"] and out["axis"] == "height"
    lab = np.array([out["key_labels"][(f"w{w}", 0)] for w in range(len(hidden))])
    assert (lab == 1 - hidden).mean() > 0.9                    # the lowered class is LEVEL (ManiTo)


def test_tone_lexicon_roundtrip(tmp_path):
    from meiteilon.frontend.tokenizer import Tokenizer
    from meiteilon.tone.lexicon import ToneLexicon, load_tone_labels

    lex = ToneLexicon.from_keys({("ꯃꯤꯑꯣꯏ", 0): 1, ("ꯃꯤꯑꯣꯏ", 1): 0, ("ꯆꯠꯂꯤ", 1): 0},
                                {"ꯃꯤꯑꯣꯏ": 2, "ꯆꯠꯂꯤ": 2}, ["LEVEL", "FALL"], 2, {"note": np.float32(0.5)})
    assert lex.words == {"ꯃꯤꯑꯣꯏ": [1, 0], "ꯆꯠꯂꯤ": [-1, 0]}
    lex.save(tmp_path / "lex.json")
    back = load_tone_labels(str(tmp_path / "lex.json"))
    assert isinstance(back, ToneLexicon) and back.words == lex.words and back.names == ["LEVEL", "FALL"]
    ts = Tokenizer("parser")("ꯃꯤꯑꯣꯏ ꯑꯃ ꯆꯠꯂꯤ꯫")
    assert back.labels_for(ts).tolist() == [1, 0, -1, -1, -1, 0]   # ꯑꯃ (2 syllables) is not in the lexicon
    (tmp_path / "per_utt.json").write_text('{"k": 2, "labels": {"u1": [0, 1]}}')
    assert load_tone_labels(str(tmp_path / "per_utt.json")) == {"u1": [0, 1]}
