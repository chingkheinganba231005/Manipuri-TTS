import os
import sys
import time
from pathlib import Path

import pytest

from meiteilon.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_inherit_and_overrides():
    cfg = load_config([str(CONFIGS / "E_full.yaml")], ["train.lr=1e-4", "train.max_steps=5000", "model.n_tones=3"])
    assert cfg.model.prosody == "flow"                 # from E_full.yaml
    assert cfg.model.d_model == 256                    # from base.yaml
    assert cfg.train.lr == pytest.approx(1e-4) and isinstance(cfg.train.lr, float)
    assert cfg.train.max_steps == 5000 and isinstance(cfg.train.max_steps, int)
    assert cfg.model.n_tones == 3


def test_phrasing_settings_and_ablation():
    cfg = load_config([str(CONFIGS / "B_parser.yaml")])
    assert cfg.model.phrasing is True and [float(v) for v in cfg.model.break_ms] == [80.0, 300.0]
    assert cfg.model.pause_penalty == 1.0
    cfg = load_config([str(CONFIGS / "B_nophrase.yaml")], ["model.break_ms=[60, 250, 600]"])
    assert cfg.model.phrasing is False and cfg.model.prosody == "none"
    assert cfg.train.out_dir == "runs/B_nophrase" and cfg.model.break_ms == [60, 250, 600]
    assert cfg.model.pause_penalty == 1.0   # the ablation aligns pauses the same way


def test_every_config_loads():
    for path in sorted(CONFIGS.glob("*.yaml")):
        if path.name != "debug_tiny.yaml":
            assert load_config([str(path)]).model.n_mels == 100, path.name


def test_later_files_win():
    cfg = load_config([str(CONFIGS / "E_full.yaml"), str(CONFIGS / "debug_tiny.yaml")])
    assert cfg.model.d_model == 64 and cfg.model.prosody == "flow"
    assert cfg.train.max_steps == 40


def test_null_clears_optional_paths_but_none_stays():
    cfg = load_config([str(CONFIGS / "E_full.yaml")],
                      ["train.tone_labels=null", "train.init_from=~", "model.n_tones=0", "train.synth_vocoder=none"])
    assert cfg.train.tone_labels is None and cfg.train.init_from is None
    assert cfg.train.synth_vocoder == "none"


def test_bad_overrides():
    with pytest.raises(ValueError):
        load_config([], ["max_steps=10"])
    with pytest.raises(KeyError):
        load_config([], ["train.no_such_key=1"])
    with pytest.raises(ValueError):
        load_config([], ["train.max_steps=1.5"])


def test_prune_checkpoints(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from prune_checkpoints import prune
    finally:
        sys.path.pop(0)
    old = time.time() - 3600
    for step in (5000000, 5005000, 5010000, 5015000):
        for prefix in ("g", "do"):
            p = tmp_path / f"{prefix}_{step:08d}"
            p.write_bytes(b"x")
            os.utime(p, (old, old))
    (tmp_path / "bigvgan_generator.pt").write_bytes(b"x")
    fresh = tmp_path / "g_05020000"
    fresh.write_bytes(b"x")                            # just written: kept, counts as newest
    removed = {p.name for p in prune(tmp_path, keep=2)}
    assert removed == {"g_05000000", "g_05005000", "g_05010000", "do_05000000", "do_05005000"}
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["bigvgan_generator.pt", "do_05010000", "do_05015000", "g_05015000", "g_05020000"]


def test_precision_on_cpu(monkeypatch):
    import torch

    import meiteilon.train as train_module
    cpu = torch.device("cpu")
    assert train_module.resolve_precision("fp32", cpu) == "fp32"
    monkeypatch.setattr(train_module, "cpu_has_bf16", lambda: True)
    assert train_module.resolve_precision("bf16", cpu) == "bf16"     # AMX / AVX512-BF16: bf16 autocast
    assert train_module.resolve_precision("fp16", cpu) == "fp32"
    with train_module.autocast(cpu, "bf16"):
        assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
    monkeypatch.setattr(train_module, "cpu_has_bf16", lambda: False)
    assert train_module.resolve_precision("bf16", cpu) == "fp32"     # emulated bf16 would be slower
