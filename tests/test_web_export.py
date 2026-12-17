"""The browser export (meiteilon.web_export): the ONNX-friendly helpers equal the originals, and an
exported model synthesizes what PyTorch synthesizes from the same noise."""

import importlib.util

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from meiteilon.config import Config
from meiteilon.frontend.tokenizer import ROLES, PARSER_SYMBOLS, R_BREAK, Tokenizer
from meiteilon.model.phrasing import phrase_positions
from meiteilon.model.prosody import render_contour
from meiteilon.web_export import _fixed_channel_forward, phrase_positions_onnx, render_contour_onnx
from tests.test_model import TEXTS, tiny_cfg

HAS_ONNX = importlib.util.find_spec("onnx") is not None and importlib.util.find_spec("onnxruntime") is not None


def test_phrase_positions_without_cummax():
    tok = Tokenizer("parser")
    g = torch.Generator().manual_seed(0)
    for text in TEXTS + ["ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ, ꯅꯪ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ? ꯑꯩ ꯂꯥꯛꯀꯅꯤ꯫"]:
        ts = tok(text)
        word_idx = torch.from_numpy(ts.word_idx)[None]
        mask = torch.ones_like(word_idx, dtype=torch.bool)
        for strong in [torch.from_numpy(ts.role == R_BREAK)[None], torch.rand(word_idx.shape, generator=g) > 0.6]:
            for a, b in zip(phrase_positions(word_idx, strong, mask), phrase_positions_onnx(word_idx, strong, mask)):
                assert torch.equal(a, b)


def test_render_contour_without_searchsorted():
    g = torch.Generator().manual_seed(1)
    for S, T in [(1, 5), (6, 40), (13, 97)]:
        d = torch.randint(1, 6, (1, S), generator=g).float()
        ends = torch.cumsum(d, 1) + 2
        starts = ends - torch.randint(0, 4, (1, S), generator=g).float()
        valid = torch.rand(1, S, generator=g) > 0.2
        points = torch.randn(1, S, 4, generator=g)
        ref = render_contour(points, starts, ends, valid, T)
        got = render_contour_onnx(points, starts, ends, valid, torch.arange(T, dtype=torch.float32))
        assert torch.allclose(ref, got, atol=1e-6)


class UpSample1d(nn.Module):
    """BigVGAN's anti-aliased upsampler (alias_free_activation/torch/resample.py), filter random."""

    def __init__(self, ratio=2, kernel_size=12):
        super().__init__()
        self.ratio, self.kernel_size, self.stride = ratio, kernel_size, ratio
        self.pad = kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (kernel_size - self.stride) // 2
        self.pad_right = self.pad * self.stride + (kernel_size - self.stride + 1) // 2
        self.register_buffer("filter", torch.randn(1, 1, kernel_size))

    def forward(self, x):
        _, C, _ = x.shape
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(x, self.filter.expand(C, -1, -1), stride=self.stride, groups=C)
        return x[..., self.pad_left: -self.pad_right]


def test_polyphase_upsampler_equals_the_transposed_convolution():
    torch.manual_seed(0)
    for ratio, k in [(2, 12), (3, 12)]:
        up = UpSample1d(ratio, k)
        x = torch.randn(1, 7, 33)
        ref = up(x)
        _fixed_channel_forward(up, 7)
        assert torch.allclose(up(x), ref, atol=1e-5)


def _tiny_checkpoint(path):
    torch.manual_seed(0)
    cfg = Config()
    cfg.model = tiny_cfg(prosody="flow", n_tones=2, quality_bins=3, cfm_cond_drop=0.2)
    n_mels = cfg.model.n_mels
    meta = {"format": "meiteilon-tts-1", "tokenizer": "parser", "symbols": list(PARSER_SYMBOLS), "roles": list(ROLES),
            "speakers": ["F", "M"], "styles": ["NEWS", "BOOK"], "mel_mean": [-5.0 + 0.01 * i for i in range(n_mels)],
            "mel_std": [1.5] * n_mels, "mel": {"sample_rate": 24000, "hop_length": 256, "n_mels": n_mels},
            "calibration": {"dur_scale": 1.07, "break_bias": [[0.0, 0.3, 0.6], [0.0, 0.6, 0.0]],
                            "temperature": 0.7, "guidance": 1.5, "quality": 2}}
    from meiteilon.utils import build_model
    model = build_model(cfg, meta)
    with torch.no_grad():                      # zero-initialized heads would make the check trivial
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    torch.save({"config": cfg.to_dict(), "meta": meta, "model": model.state_dict()}, path)


@pytest.mark.skipif(not HAS_ONNX, reason="needs onnx and onnxruntime")
def test_export_matches_pytorch(tmp_path):
    from meiteilon.web_export import check_parity, export_all
    ckpt = tmp_path / "tiny.pt"
    _tiny_checkpoint(ckpt)
    meta = export_all(ckpt, tmp_path / "web", with_vocoder=False)
    assert set(meta["files"]) == {"text.onnx", "prosody.onnx", "flow.onnx"}
    assert meta["sampling"]["guidance"] == 1.5 and meta["sampling"]["quality"] == 2
    rows = check_parity(ckpt, tmp_path / "web", ["ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ, ꯅꯪ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ? ꯂꯥꯏ ꯀꯧꯏ꯫"], n_steps=4)
    assert len(rows) == 2
    for r in rows:
        assert r["durations_equal"] and r["tones_equal"] and r["breaks_equal"], r
        assert r["lf0_max_diff"] < 1e-2 and r["mel_max_diff"] < 2e-2, r
