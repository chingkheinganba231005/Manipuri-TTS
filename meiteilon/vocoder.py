"""BigVGAN-v2 vocoder (NVIDIA, MIT license): pretrained or fine-tuned on Rasa.

    from meiteilon.vocoder import Vocoder
    voc = Vocoder()                                  # nvidia/bigvgan_v2_24khz_100band_256x
    voc = Vocoder(generator="exp/bigvgan_mni/g_05010000")  # a fine-tuned generator
    wav = voc(log_mel)                               # [B, 100, T] natural-log mel -> [B, T*256]

The model code ships inside the Hugging Face repository next to the weights.
It is imported from that folder; its config and generator weights are read
directly (not through the hub mixin), so the loader does not depend on the
installed huggingface_hub version. The mel settings in the vocoder's config
are checked against meiteilon.audio.MelConfig: a mismatch would make silent
garbage, so it is an error.

Resynthesis check (vocode ground-truth mels, listen before training anything):
    python -m meiteilon.vocoder --data_dir data/rasa_mni --split val --n 8 --out resynth/
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .audio import MelConfig

BIGVGAN_REPO = "nvidia/bigvgan_v2_24khz_100band_256x"
_CODE_FILES = ["*.py", "config.json", "alias_free_activation/**", "LICENSE"]
_GENERIC_MODULES = ("env", "utils", "activations", "meldataset")


def fetch_bigvgan(source: str = BIGVGAN_REPO, token: str | None = None, weights: bool = True) -> Path:
    """Local folder with BigVGAN's code, config and (optionally) generator weights."""
    if os.path.isdir(source):
        return Path(source)
    from huggingface_hub import snapshot_download
    patterns = _CODE_FILES + (["bigvgan_generator.pt"] if weights else [])
    return Path(snapshot_download(source, allow_patterns=patterns, token=token))


def import_bigvgan(code_dir: str | Path):
    """Import bigvgan.py from `code_dir`. BigVGAN's helper modules have generic
    names (utils, env, ...); other modules with those names are put back after."""
    code_dir = str(Path(code_dir).resolve())
    if "bigvgan" in sys.modules and getattr(sys.modules["bigvgan"], "__file__", "").startswith(code_dir):
        return sys.modules["bigvgan"]
    saved = {k: sys.modules.pop(k) for k in _GENERIC_MODULES + ("bigvgan",) if k in sys.modules}
    sys.path.insert(0, code_dir)
    try:
        module = importlib.import_module("bigvgan")
    finally:
        sys.path.remove(code_dir)
        for k in _GENERIC_MODULES:
            sys.modules.pop(k, None)
        sys.modules.update({k: v for k, v in saved.items() if k != "bigvgan"})
    return module


def _load_generator_state(path: str | Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return ck["generator"] if "generator" in ck else ck


class Vocoder(torch.nn.Module):
    def __init__(self, source: str = BIGVGAN_REPO, generator: str | None = None, device: str | torch.device = "cpu",
                 use_cuda_kernel: bool = False, token: str | None = None, mel: MelConfig = MelConfig()):
        super().__init__()
        folder = fetch_bigvgan(source, token, weights=generator is None)
        bigvgan = import_bigvgan(folder)
        h = bigvgan.AttrDict(json.loads((folder / "config.json").read_text()))
        voc_mel = MelConfig.from_bigvgan(h)
        if voc_mel != mel:
            raise ValueError(f"vocoder mel settings {voc_mel} differ from the TTS features {mel}")
        net = bigvgan.BigVGAN(h, use_cuda_kernel=use_cuda_kernel)
        state = _load_generator_state(generator or folder / "bigvgan_generator.pt")
        try:
            net.load_state_dict(state)
            net.remove_weight_norm()
        except RuntimeError:  # a generator saved without weight norm
            net.remove_weight_norm()
            net.load_state_dict(state)
        self.net = net.eval().to(device)
        self.mel = mel
        self.source = str(generator or source)

    @property
    def sample_rate(self) -> int:
        return self.mel.sample_rate

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    @torch.inference_mode()
    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """[B, n_mels, T] or [n_mels, T] natural-log mel -> waveform [B, T * hop] in [-1, 1]."""
        if log_mel.dim() == 2:
            log_mel = log_mel[None]
        wav = self.net(log_mel.to(self.device, torch.float32))
        return wav.squeeze(1).clamp(-1.0, 1.0)


def _resynthesis(args: argparse.Namespace) -> None:
    import soundfile as sf
    from .data.dataset import read_manifest
    rows = read_manifest(Path(args.data_dir) / f"{args.split}.jsonl")[: args.n]
    voc = Vocoder(args.source, args.generator, device=args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        mel = torch.from_numpy(np.load(Path(args.data_dir) / r["mel"]).astype(np.float32))
        wav = voc(mel)[0].cpu().numpy()
        sf.write(out / f"{r['id']}_resynth.wav", wav, voc.sample_rate)
        ref, _ = sf.read(Path(args.data_dir) / r["wav"], dtype="float32")
        sf.write(out / f"{r['id']}_original.wav", ref, voc.sample_rate)
        print(r["id"], f"{len(wav) / voc.sample_rate:.2f}s")
    print(f"wrote {2 * len(rows)} files to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Vocode ground-truth mels to check the vocoder on Rasa audio.")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="resynth")
    ap.add_argument("--source", default=BIGVGAN_REPO, help="HF repo id or local BigVGAN folder")
    ap.add_argument("--generator", default=None, help="fine-tuned generator checkpoint (g_XXXXXXXX)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    _resynthesis(ap.parse_args())


if __name__ == "__main__":
    main()
