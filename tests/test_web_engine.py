"""web/engine.js (the page's synthesis loop) against the Python reference of the same loop
(meiteilon.web_export.OnnxPipeline), on the same exported graphs and the same noise.

Needs Node.js, onnxruntime-node (folder in ORT_NODE_DIR) and an exported model (WEB_MODEL_DIR,
written by python -m meiteilon.web_export); skipped otherwise."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node") or ("/opt/node22/bin/node" if Path("/opt/node22/bin/node").exists() else None)
MODEL = os.environ.get("WEB_MODEL_DIR")
ORT_NODE = os.environ.get("ORT_NODE_DIR")
pytestmark = pytest.mark.skipif(not (NODE and MODEL and ORT_NODE and Path(MODEL, "meta.json").exists()),
                                reason="needs Node.js, ORT_NODE_DIR and WEB_MODEL_DIR")


def fixed(n: int, off: float) -> np.ndarray:
    return (np.sin(np.arange(n) * 0.731 + off) * 1.3).astype(np.float32)


def run_js(args: dict) -> dict:
    res = subprocess.run([NODE, str(ROOT / "tests" / "web_engine_cli.mjs"), MODEL, json.dumps(args)],
                         capture_output=True, text=True, timeout=900, env={**os.environ, "ORT_NODE_DIR": ORT_NODE})
    assert res.returncode == 0, res.stderr[-2000:]
    return json.loads(res.stdout)


@pytest.mark.parametrize("text", ["ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫", "ꯀꯔꯤ, ꯅꯍꯥꯛ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ? ꯲꯰꯲꯴ ꯗ ꯑꯩ ꯂꯥꯛꯀꯅꯤ!"])
def test_engine_matches_python_pipeline(text):
    from meiteilon.frontend.normalize import normalize_text
    from meiteilon.frontend.tokenizer import Tokenizer
    from meiteilon.synthesize import split_sentences
    from meiteilon.web_export import OnnxPipeline
    vocoder = Path(MODEL, "vocoder.onnx").exists()
    js = run_js({"text": text, "speaker": "M", "style": "NEWS", "n_steps": 8, "noise": "fixed", "vocoder": vocoder})
    pipe = OnnxPipeline(MODEL, vocoder=vocoder)
    meta = pipe.meta
    tok = Tokenizer("parser")
    sents = split_sentences(normalize_text(text))
    assert len(js["sentences"]) == len(sents)
    for (sent, _), j in zip(sents, js["sentences"]):
        ts = tok(sent)
        feeds = {k: v[None].astype(np.int64) for k, v in ts.as_dict().items()}
        S = max(ts.n_syllables, 1)
        o = pipe.sentence(feeds, meta["speakers"].index("M"), meta["styles"].index("NEWS"),
                          fixed(S * meta["n_points"], 0.25).reshape(1, S, -1),
                          lambda T: fixed(meta["n_mels"] * T, 1.5).reshape(1, meta["n_mels"], T), n_steps=8,
                          vocode=vocoder)
        assert j["durations"] == o["durations"][0].tolist()
        assert j["breaks"] == o["breaks"][0].tolist() and j["tones"] == o["tones"][0].tolist()
        assert np.abs(np.asarray(j["mel"]).reshape(o["mel"].shape) - o["mel"]).max() < 1e-3
        if vocoder:
            assert np.abs(np.asarray(j["wav"]) - o["wav"]).max() < 1e-3


def test_engine_synthesizes_text_end_to_end():
    js = run_js({"text": "ꯑꯩ ꯂꯥꯛꯂꯤ꯫ ꯅꯍꯥꯛ ꯀꯗꯥꯏꯗ?", "speaker": "F", "style": "NEWS", "n_steps": 4, "noise": "seeded",
                 "vocoder": Path(MODEL, "vocoder.onnx").exists()})
    assert js["sampleRate"] == 24000 and js["samples"] > 24000 * 0.5 and 0 < js["peak"] <= 1.0
    first = np.asarray(js["first"])
    assert np.all(np.isfinite(first)) and np.abs(first).max() < 6
