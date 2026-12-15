"""End-to-end run on a tiny synthetic corpus with the Rasa layout:

prepare -> train B -> resume -> discover tones -> pretrain a text BERT -> warm-start
E with tone labels and the frozen BERT -> synthesize (no vocoder) -> export.

It checks that the stages fit together, not quality. Under a minute on a CPU;
skip it with  pytest -m "not slow".
"""

from __future__ import annotations

import json
import math
import os
import runpy
import signal
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from meiteilon.audio import MelConfig
from meiteilon.config import load_config
from meiteilon.data import prepare_rasa
from meiteilon.synthesize import MeiteiLonTTS
from meiteilon.tone import discover
from meiteilon.train import train
from meiteilon.utils import load_checkpoint, load_model

from .fake_rasa import make_fake_rasa

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _train_overrides(data: Path, out: Path, steps: int) -> list[str]:
    return [f"train.data_dir={data}", f"train.out_dir={out}", f"train.max_steps={steps}",
            "train.warmup_steps=2", "train.log_every=2", "train.val_every=3", "train.save_every=3",
            f"train.synth_every={steps}", "train.n_synth=1", "train.synth_vocoder=none",
            "train.max_frames_per_batch=3000", "train.num_workers=0", "train.precision=fp32"]


def _log(out: Path, kind: str) -> list[dict]:
    rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("kind") == kind]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("rasa")
    pq_dir = make_fake_rasa(root / "Manipuri", n_train=28, n_test=4, seed=3)
    data = root / "data"
    for d in ("wavs", "mels", "f0", "shards"):
        (data / d).mkdir(parents=True)
    for shard in sorted(pq_dir.glob("*.parquet")):
        _, n, failed = prepare_rasa._process_shard((str(shard), str(data), MelConfig().to_dict(), "praat", 0))
        assert failed == 0 and n > 0
    prepare_rasa.finalize(data, min_dur=0.3, max_dur=20.0, val_frac=0.02, seed=0, f0_method="praat")
    return data


def test_prepare(corpus: Path):
    stats = json.loads((corpus / "stats.json").read_text(encoding="utf-8"))
    assert stats["f0_method"] == "praat"
    assert set(stats["speakers"]) <= {"F", "M"}
    counts = {k: v["utterances"] for k, v in stats["counts"].items()}
    assert counts["train"] > 0 and counts["val"] >= 2 and counts["test"] > 0
    hop = MelConfig().hop_length
    for line in (corpus / "train.jsonl").read_text(encoding="utf-8").splitlines()[:5]:
        r = json.loads(line)
        wav, sr = sf.read(corpus / r["wav"])
        mel = np.load(corpus / r["mel"])
        f0 = np.load(corpus / r["f0"])
        assert sr == MelConfig().sample_rate
        assert len(wav) == r["frames"] * hop == mel.shape[1] * hop  # whole hops, as BigVGAN expects
        assert mel.shape[0] == MelConfig().n_mels and len(f0) == mel.shape[1]
        assert (f0 > 0).mean() > 0.3  # the synthetic speech is mostly voiced


@pytest.fixture(scope="module")
def baseline(corpus: Path, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("runs") / "B"
    cfg = load_config([str(CONFIGS / "B_parser.yaml"), str(CONFIGS / "debug_tiny.yaml")],
                      _train_overrides(corpus, out, steps=6))
    train(cfg, device="cpu")
    return out


def test_train_and_resume(corpus: Path, baseline: Path):
    for name in ("last.pt", "best.pt", "step_0000006.pt", "config.yaml"):
        assert (baseline / name).exists(), name
    logged = _log(baseline, "train")
    assert logged and all(math.isfinite(r["total"]) for r in logged)
    assert all(math.isfinite(r["break"]) for r in logged)  # phrasing is on by default
    assert _log(baseline, "val")
    assert list((baseline / "samples").rglob("*.png"))
    cfg = load_config([str(baseline / "config.yaml")], ["train.max_steps=8"])
    train(cfg, device="cpu")
    assert load_checkpoint(baseline / "last.pt")["step"] == 8


def test_timed_saves_and_sigterm(corpus: Path, tmp_path: Path, monkeypatch, capsys):
    import meiteilon.train as train_module
    out = tmp_path / "B_nophrase"
    overrides = _train_overrides(corpus, out, steps=4) + ["train.save_every=1000", "train.save_every_minutes=1e-6"]
    handler = signal.getsignal(signal.SIGTERM)
    train(load_config([str(CONFIGS / "B_nophrase.yaml"), str(CONFIGS / "debug_tiny.yaml")], overrides), device="cpu")
    assert "saved last.pt at step 3" in capsys.readouterr().out   # by time, between step snapshots
    assert [p.name for p in out.glob("step_*.pt")] == ["step_0000004.pt"]  # the snapshot at the end
    assert load_checkpoint(out / "last.pt")["step"] == 4
    assert "break" not in _log(out, "train")[-1]                    # trained without phrasing
    assert signal.getsignal(signal.SIGTERM) is handler

    # a terminated run saves last.pt like an interrupted one
    log = train_module.Logger.log

    def log_then_terminate(self, step, values, prefix):
        log(self, step, values, prefix)
        if prefix == "train" and step >= 6:
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(train_module.Logger, "log", log_then_terminate)
    with pytest.raises(KeyboardInterrupt):
        train(load_config([str(out / "config.yaml")], ["train.max_steps=20", "train.save_every_minutes=0"]),
              device="cpu")
    assert load_checkpoint(out / "last.pt")["step"] == 6
    assert not list(out.glob("*.tmp"))
    assert signal.getsignal(signal.SIGTERM) is handler


def test_intelligibility_during_training(corpus: Path, tmp_path: Path, monkeypatch):
    """train.synth_asr: CER and WER logged at each synth step, best_asr.pt kept (stand-in vocoder and ASR)."""
    import torch

    import meiteilon.asr as asr_module
    import meiteilon.train as train_module

    class FakeVocoder:
        sample_rate = 24000

        def __call__(self, mel):
            return torch.zeros(mel.shape[0], mel.shape[-1] * 256)

    class FakeASR:
        def __init__(self, *args, **kwargs):
            self.source = "fake"

        def transcribe(self, wav, sample_rate):
            return "ꯑꯃ"

    monkeypatch.setattr(train_module.SampleWriter, "_get_vocoder", lambda self: FakeVocoder())
    monkeypatch.setattr(asr_module, "ManipuriASR", FakeASR)
    out = tmp_path / "B_asr"
    overrides = _train_overrides(corpus, out, steps=4) + ["train.synth_every=2", "train.synth_asr=true",
                                                          "train.n_asr=2"]
    train(load_config([str(CONFIGS / "B_parser.yaml"), str(CONFIGS / "debug_tiny.yaml")], overrides), device="cpu")
    scores = _log(out, "asr")
    assert [r["step"] for r in scores] == [2, 4]
    assert all(0 < r["cer"] <= 1 and 0 < r["wer"] <= 1 for r in scores)
    assert (out / "best_asr.pt").exists()
    assert load_checkpoint(out / "last.pt")["best_cer"] == pytest.approx(min(r["cer"] for r in scores), abs=1e-6)


@pytest.fixture(scope="module")
def tones(corpus: Path, baseline: Path, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("tones")
    # A few training steps give a rough alignment with very short rhymes, hence --min_frames 1.
    argv = ["discover", "--ckpt", str(baseline / "last.pt"), "--data_dir", str(corpus), "--out", str(out),
            "--k", "2", "--k_max", "2", "--min_count", "1", "--min_posterior", "0.5", "--min_frames", "1",
            "--num_workers", "0", "--device", "cpu"]
    old = sys.argv
    sys.argv = argv
    try:
        discover.main()
    finally:
        sys.argv = old
    return out


def test_tone_discovery(corpus: Path, tones: Path):
    labels = json.loads((tones / "tone_labels.json").read_text(encoding="utf-8"))
    assert labels["k"] == 2 and len(labels["names"]) == 2
    train_ids = {json.loads(line)["id"] for line in (corpus / "train.jsonl").read_text(encoding="utf-8").splitlines()}
    assert train_ids <= set(labels["labels"])
    assert any(t >= 0 for seq in labels["labels"].values() for t in seq)
    for name in ("tone_model.pkl", "tone_report.md", "tone_report.json", "tone_lexicon.tsv", "tone_lexicon.json"):
        assert (tones / name).exists(), name
    pauses = json.loads((tones / "tone_report.json").read_text(encoding="utf-8"))["pauses"]
    assert pauses["spoken_phrases"] and pauses["spaces"] > 0 and 0 <= pauses["share"] <= 1
    assert pauses["pause_frames"] > 0 and pauses["on_boundaries"] > 0.9   # the fake corpus pauses between words
    assert "aligned to a space" in (tones / "tone_report.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def bert(corpus: Path, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("runs") / "bert"
    old = sys.argv
    sys.argv = ["text_pretrain", "--manifest", str(corpus / "train.jsonl"), "--exclude", str(corpus / "val.jsonl"),
                str(corpus / "test.jsonl"), "--out", str(out), "--steps", "2", "--eval_every", "2", "--d", "32",
                "--layers", "1", "--heads", "2", "--kernel", "3", "--batch_tokens", "600", "--warmup", "1",
                "--min_words", "1", "--bf16", "0"]
    try:
        runpy.run_module("meiteilon.text_pretrain", run_name="__main__")
    finally:
        sys.argv = old
    return out / "bert.pt"


@pytest.fixture(scope="module")
def full(corpus: Path, baseline: Path, tones: Path, bert: Path, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("runs") / "E"
    overrides = _train_overrides(corpus, out, steps=3) + [
        f"train.init_from={baseline / 'last.pt'}", f"train.tone_labels={tones / 'tone_lexicon.json'}",
        f"model.text_bert={bert}"]
    train(load_config([str(CONFIGS / "E_full.yaml"), str(CONFIGS / "debug_tiny.yaml")], overrides), device="cpu")
    return out


def test_full_model_trains_with_tones(full: Path):
    logged = _log(full, "train")
    assert logged and all(math.isfinite(r["total"]) for r in logged)
    assert {"prosody", "tone"} <= set(logged[-1])


def test_full_model_carries_its_bert(full: Path, bert: Path, tmp_path: Path):
    ck = load_checkpoint(full / "last.pt")
    assert ck["config"]["model"]["text_bert_arch"]["d"] == 32 and ck["meta"]["text_bert"]["step"] == 2
    assert any(k.startswith("encoder.bert.bert.") for k in ck["model"])
    moved = tmp_path / "elsewhere.pt"
    bert.rename(moved)                       # the TTS checkpoint rebuilds without the BERT file
    try:
        model, cfg, _ = load_model(full / "last.pt")
        assert model.encoder.bert is not None
    finally:
        moved.rename(bert)


def test_synthesize_and_export(full: Path, tmp_path: Path):
    tts = MeiteiLonTTS(full / "last.pt", vocoder="none", device="cpu")
    wav, sr, details = tts("ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫ ꯅꯪ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ?", n_steps=2, return_details=True)
    assert wav is None and sr == MelConfig().sample_rate
    assert len(details["mels"]) == 2  # two sentences
    for mel in details["mels"]:
        assert mel.shape[0] == MelConfig().n_mels and mel.shape[1] > 0
        assert bool(mel.isfinite().all())
    table = tts.explain("ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫")
    assert "syllable" in table and "ꯌꯨꯝ" in table and "gap_after" in table
    # gaps forced by word number (counted over the whole text) reach the model
    _, _, details = tts("ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫ ꯅꯪ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ?", n_steps=2, return_details=True,
                        breaks={0: "long", 1: "none", 3: 2})
    first, second = details["sentences"]
    assert first["breaks"][0, first["tokens"].sym == 4].tolist() == [2, 0]   # spaces after words 0 and 1
    assert second["breaks"][0, second["tokens"].sym == 4].tolist()[0] == 2   # word 3 = 1st of the 2nd sentence
    assert "long" in tts.explain("ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫", breaks="0:long").splitlines()[2]
    with pytest.raises(ValueError):
        tts("ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫", breaks={7: "long"})

    dst = tmp_path / "E_small.pt"
    old = sys.argv
    sys.argv = ["export_model.py", str(full / "last.pt"), str(dst)]
    try:
        runpy.run_path(str(ROOT / "scripts" / "export_model.py"), run_name="__main__")
    finally:
        sys.argv = old
    model, cfg, meta = load_model(dst, "cpu")
    assert meta["tokenizer"] == "parser" and cfg.model.n_tones == 2
    assert dst.stat().st_size < (full / "last.pt").stat().st_size / 2


def test_calibrate_and_use(corpus: Path, full: Path, tmp_path: Path, monkeypatch):
    from meiteilon import calibrate
    dst = tmp_path / "calibrated.pt"
    monkeypatch.setattr(sys, "argv", ["calibrate", "--ckpt", str(full / "last.pt"), "--data_dir", str(corpus),
                                      "--out", str(dst), "--device", "cpu"])
    calibrate.main()
    calib = load_checkpoint(dst)["meta"]["calibration"]
    assert calib["dur_scale"] > 0 and len(calib["break_bias"]) == 2 and calib["split"] == "val"
    assert "calibration" not in load_checkpoint(full / "last.pt")["meta"]       # --out leaves the source alone
    tts = MeiteiLonTTS(dst, vocoder="none", device="cpu")
    assert tts.calibration["dur_scale"] == calib["dur_scale"]
    text = "ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫"
    tts.calibration["dur_scale"] = 3.0          # every syllable three times as long
    _, _, slow = tts(text, n_steps=1, return_details=True)
    tts.use_calibration = False
    _, _, plain = tts(text, n_steps=1, return_details=True)
    assert slow["mels"][0].shape[1] > 1.5 * plain["mels"][0].shape[1]   # pauses are not scaled
    # tuned sampling (calibrate --tune) becomes the synthesizer's default
    from meiteilon.calibrate import save_calibration
    save_calibration(dst, dst, {**calib, "temperature": 0.3, "guidance": 0.0})
    assert MeiteiLonTTS(dst, vocoder="none", device="cpu").temperature == 0.3


def test_quality_classes_in_training(corpus: Path, tmp_path: Path):
    from meiteilon.calibrate import save_calibration
    from meiteilon.data.dataset import read_manifest
    rows = [r for s in ("train", "val") for r in read_manifest(corpus / f"{s}.jsonl")]
    qfile = corpus / "quality.json"
    qfile.write_text(json.dumps({r["id"]: 3.0 + 0.1 * (i % 7) for i, r in enumerate(rows)}))
    try:
        out = tmp_path / "Q"
        train(load_config([str(CONFIGS / "B_parser.yaml"), str(CONFIGS / "debug_tiny.yaml")],
                          _train_overrides(corpus, out, steps=2) + ["model.quality_bins=3"]), device="cpu")
    finally:
        qfile.unlink()
    ck = load_checkpoint(out / "last.pt")
    q = ck["meta"]["quality"]
    assert q["bins"] == 3 and len(q["edges"]) == 2 and q["scored"] == len(rows)
    assert "quality.weight" in ck["model"]
    tts = MeiteiLonTTS(out / "last.pt", vocoder="none", device="cpu")
    assert tts.quality == 0                                    # untuned: "unknown"
    save_calibration(out / "last.pt", tmp_path / "tuned.pt", {"quality": 3})
    tts = MeiteiLonTTS(tmp_path / "tuned.pt", vocoder="none", device="cpu")
    assert tts.quality == 3
    _, _, details = tts("ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫", n_steps=1, return_details=True)
    assert bool(details["mels"][0].isfinite().all())
