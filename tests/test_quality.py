import json

import numpy as np
import torch

from meiteilon.calibrate import pick_quality, tuned_sampling
from meiteilon.data.dataset import collate
from meiteilon.data.quality import load_scores, quality_classes, residual_quality, score_corpus
from meiteilon.frontend.tokenizer import ROLES, Tokenizer
from meiteilon.model.acoustic import MeiteiLonModel
from tests.test_model import make_batch, tiny_cfg


def _rows(n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows, scores, true = [], {}, {}
    for i in range(n):
        spk, sty = ("F", "M")[i % 2], ("BOOK", "SAD")[(i // 2) % 2]
        dur = float(rng.uniform(2, 12))
        good = float(rng.normal())
        rows.append({"id": f"u{i}", "speaker": spk, "style": sty, "duration": dur})
        # style and length move the raw score; "good" is what the class should capture
        scores[f"u{i}"] = 4.0 - (0.8 if sty == "SAD" else 0) - 0.3 * np.log(dur) + 0.2 * good
        true[f"u{i}"] = good
    return rows, scores, true


def test_residual_removes_style_and_length():
    rows, scores, true = _rows()
    res = residual_quality(rows, scores)
    ids = list(res)
    assert abs(np.corrcoef([res[i] for i in ids], [true[i] for i in ids])[0, 1]) > 0.95
    raw = np.corrcoef([scores[i] for i in ids], [true[i] for i in ids])[0, 1]
    assert raw < 0.6                       # the raw score is mostly style and length
    sad = [res[r["id"]] for r in rows if r["style"] == "SAD"]
    assert abs(np.mean(sad)) < 1e-9


def test_classes_are_quantiles_and_reuse_training_edges():
    rows, scores, _ = _rows()
    cls, edges = quality_classes(rows, scores, 4)
    assert len(edges) == 3 and sorted(set(cls.values())) == [1, 2, 3, 4]
    counts = np.bincount(list(cls.values()))[1:]
    assert counts.min() >= 45 and counts.max() <= 55
    other, same = quality_classes(rows[:40], scores, 4, edges)
    assert same == edges and set(other.values()) <= {1, 2, 3, 4}
    scores.pop("u0")
    assert "u0" not in quality_classes(rows, scores, 4)[0]      # unscored: left out, class 0 downstream
    assert quality_classes(rows, {}, 4) == ({}, [])


def test_load_scores(tmp_path):
    (tmp_path / "quality.json").write_text(json.dumps({"a": 3.5, "b": {"utmos": 4.1}, "c": None}))
    assert load_scores(tmp_path) == {"a": 3.5, "b": 4.1}
    assert load_scores(tmp_path / "missing") == {}


def test_score_corpus_sample_is_fixed_and_extends(tmp_path, monkeypatch):
    import soundfile as sf

    import meiteilon.mos as mos

    class FakeUTMOS:
        def __init__(self, device="cpu"):
            pass

        def __call__(self, wav16):
            return float(len(wav16)) / 16000

    monkeypatch.setattr(mos, "UTMOS", FakeUTMOS)
    (tmp_path / "wavs").mkdir()
    with open(tmp_path / "train.jsonl", "w", encoding="utf-8") as fh:
        for i in range(30):
            sf.write(tmp_path / "wavs" / f"u{i}.wav", np.zeros(2400 * (i + 1), dtype="float32"), 24000)
            fh.write(json.dumps({"id": f"u{i}", "wav": f"wavs/u{i}.wav"}) + "\n")
    first = score_corpus(tmp_path, ("train",), max_clips=10, save_every=4)
    assert len(first) == 10
    assert all(abs(v - 0.1 * (int(k[1:]) + 1)) < 1e-3 for k, v in first.items())   # each clip's own score
    more = score_corpus(tmp_path, ("train",), max_clips=20)
    assert len(more) == 20 and set(first) <= set(more)   # a larger sample extends the first
    assert load_scores(tmp_path) == more


def test_model_quality_class_reaches_the_decoder_only():
    torch.manual_seed(0)
    cfg = tiny_cfg(prosody="flow", n_tones=2, quality_bins=3, quality_drop=0.0)
    tok = Tokenizer(cfg.tokenizer)
    model = MeiteiLonModel(cfg, tok.n_symbols, len(ROLES), n_speakers=2, n_styles=3)
    assert model.quality is not None and float(model.quality.weight.detach().abs().sum()) == 0.0   # starts neutral
    with torch.no_grad():  # the decoder's zero-initialized layers (output, adaptive norms) as after some training
        for p in model.decoder.parameters():
            if float(p.abs().sum()) == 0.0:
                p.normal_(0, 0.1)
    batch = make_batch(tok, cfg.n_mels, tones=True)
    batch["quality"] = torch.tensor([1, 3, 0])
    losses = model(batch, mas_backend="numba")
    losses["total"].backward()
    assert model.quality.weight.grad is not None and model.quality.weight.grad[1:].abs().sum() > 0
    with torch.no_grad():
        model.quality.weight.normal_(0, 1.0)
    model.eval()
    outs = []
    for q in (0, 3):
        torch.manual_seed(1)
        outs.append(model.synthesize(batch["tokens"], batch["x_lengths"], batch["speaker"], batch["style"],
                                     n_syllables=batch["n_syllables"], n_steps=3, prosody_steps=2, quality=q))
    assert torch.equal(outs[0]["durations"], outs[1]["durations"])          # timing is untouched
    assert not torch.allclose(outs[0]["mel"], outs[1]["mel"])              # the sound is not
    # a model without quality classes ignores the argument
    plain = MeiteiLonModel(tiny_cfg(), tok.n_symbols, len(ROLES), n_speakers=2, n_styles=3).eval()
    assert plain.quality is None
    out = plain.synthesize(batch["tokens"], batch["x_lengths"], batch["speaker"], batch["style"],
                           n_syllables=batch["n_syllables"], n_steps=2, quality=2)
    assert torch.isfinite(out["mel"]).all()


def test_collate_carries_quality_and_defaults_to_unknown():
    tok = Tokenizer()
    b = make_batch(tok)
    assert b["quality"].tolist() == [0, 0, 0]
    ts = tok("ꯂꯥꯏ ꯀꯧꯏ꯫")
    item = {"id": "x", "tokens": {k: torch.from_numpy(v) for k, v in ts.as_dict().items()}, "n_syllables": ts.n_syllables,
            "mel": torch.zeros(20, 30), "lf0": torch.zeros(30), "vuv": torch.zeros(30, dtype=torch.bool),
            "speaker": 0, "style": 0, "tone": torch.full((ts.n_syllables,), -1), "quality": 2}
    assert collate([item])["quality"].tolist() == [2]


def test_pick_quality_keeps_intelligibility():
    scores = [{"quality": 0, "cer": 0.10, "utmos": 3.5}, {"quality": 4, "cer": 0.105, "utmos": 3.8},
              {"quality": 5, "cer": 0.13, "utmos": 4.0}]
    assert pick_quality(scores, 0.01)["quality"] == 4      # class 5 sounds better but is harder to understand
    assert pick_quality(scores, 0.05)["quality"] == 5
    assert pick_quality([{"quality": 0, "cer": 0.1, "utmos": 3.9}, {"quality": 5, "cer": 0.1, "utmos": 3.7}],
                        0.01)["quality"] == 0
    # with per-sentence scores, a class whose gain over "unknown" is within noise is not taken
    noisy = [{"quality": 0, "cer": 0.10, "utmos": 3.5, "utmos_each": [3.5, 3.5, 3.5, 3.5]},
             {"quality": 4, "cer": 0.10, "utmos": 3.6, "utmos_each": [4.2, 2.9, 4.0, 3.3]}]
    assert pick_quality(noisy, 0.01)["quality"] == 0
    steady = [dict(noisy[0]), dict(noisy[1], utmos_each=[3.61, 3.59, 3.6, 3.62])]
    assert pick_quality(steady, 0.01)["quality"] == 4
    assert tuned_sampling({"calibration": {"temperature": 0.5, "guidance": 1.5, "quality": 4}}) == \
        {"temperature": 0.5, "guidance": 1.5, "quality": 4}
    assert tuned_sampling({}) == {}
