"""Automatic quality scores for synthesized speech (CPU; UTMOS also on a GPU).

* UTMOS (Saeki et al., 2022; the UTMOS22 "strong" system that won the VoiceMOS
  Challenge 2022), predicted naturalness on the 1-5 MOS scale. The TorchScript
  export `balacoon/utmos` (MIT) is used; it was traced on a GPU, so the device
  constants inside its graphs are pointed at the chosen device.
* DNSMOS P.835 (Reddy et al., 2022; MIT), signal, background and overall
  quality of the audio, from Microsoft's `sig_bak_ovr.onnx`.

Both take 16 kHz mono audio; `to16k` resamples. Models are downloaded once
into ~/.cache/meiteilon/mos (or $MEITEILON_CACHE/mos).
"""
from __future__ import annotations

import os
import urllib.request
from math import gcd
from pathlib import Path

import numpy as np

UTMOS_REPO = "balacoon/utmos"
DNSMOS_URL = "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
RATE = 16000


def cache_dir() -> Path:
    root = Path(os.environ.get("MEITEILON_CACHE", Path.home() / ".cache" / "meiteilon")) / "mos"
    root.mkdir(parents=True, exist_ok=True)
    return root


def to16k(wav: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly
    wav = np.asarray(wav, np.float32)
    if wav.ndim > 1:
        wav = wav.mean(1)
    if sr == RATE:
        return wav
    g = gcd(sr, RATE)
    return resample_poly(wav, RATE // g, sr // g).astype(np.float32)


def _device_constants(module, device: str = "cpu") -> None:
    for name in module._c._method_names():
        for node in module._c._get_method(name).graph.findAllNodes("prim::Constant"):
            if node.hasAttribute("value") and node.kindOf("value") == "s" and node.s("value").startswith("cuda"):
                node.s_("value", device)
    for child in module.children():
        _device_constants(child, device)


class UTMOS:
    """Predicted MOS of 16 kHz speech (listener id 288, the mean listener, as in the original demo)."""

    def __init__(self, path: str | Path | None = None, device: str = "cpu"):
        import torch
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(UTMOS_REPO, "utmos.jit", local_dir=cache_dir())
        self.torch = torch
        self.device = torch.device(device)
        dev = "cpu" if self.device.type == "cpu" else str(self.device if self.device.index is not None
                                                          else torch.device("cuda", torch.cuda.current_device()))
        m = torch.jit.load(str(path), map_location=dev)
        _device_constants(m, dev)
        self.model = m._model.eval()

    def __call__(self, wav16: np.ndarray) -> float:
        torch = self.torch
        with torch.no_grad():
            x = np.round(np.clip(wav16, -1, 1) * 32767).astype(np.float32) / 32768.0
            x = torch.from_numpy(x)[None, None].to(self.device)
            one = torch.ones(1, dtype=torch.int32, device=self.device)
            out = self.model(x, one * 0, one * 288)
            return float(out.mean(1).squeeze(1)[0] * 2 + 3)


class DNSMOS:
    """DNSMOS P.835 with the non-personalized polynomial mapping, 9.01 s windows hopped by 1 s
    (shorter clips are repeated to fill a window), averaged."""
    P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    WINDOW = int(9.01 * RATE)

    def __init__(self, path: str | Path | None = None):
        import onnxruntime as ort
        if path is None:
            path = cache_dir() / "sig_bak_ovr.onnx"
            if not path.exists():
                urllib.request.urlretrieve(DNSMOS_URL, path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    @classmethod
    def windows(cls, wav16: np.ndarray) -> list[np.ndarray]:
        x = np.asarray(wav16, np.float32)
        if len(x) == 0:
            return []
        while len(x) < cls.WINDOW:
            x = np.concatenate([x, x])
        n_hops = int(np.floor(len(x) / RATE) - 9.01) + 1
        return [x[i * RATE: i * RATE + cls.WINDOW] for i in range(max(1, n_hops))
                if len(x[i * RATE: i * RATE + cls.WINDOW]) == cls.WINDOW]

    def __call__(self, wav16: np.ndarray) -> dict:
        scores = []
        for seg in self.windows(wav16):
            sig, bak, ovr = self.session.run(None, {self.input: seg[None]})[0][0]
            scores.append((self.P_SIG(sig), self.P_BAK(bak), self.P_OVR(ovr)))
        if not scores:
            return {"sig": float("nan"), "bak": float("nan"), "ovrl": float("nan")}
        s = np.mean(scores, 0)
        return {"sig": float(s[0]), "bak": float(s[1]), "ovrl": float(s[2])}
