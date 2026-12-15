"""Shared helpers: seeding, EMA, learning-rate schedule, checkpoints, model loading.

Checkpoints are plain dicts of tensors and primitive values, so they load with
`torch.load(weights_only=True)`. Each one embeds everything needed to rebuild
the model and its inputs without the dataset: the config, the tokenizer mode
and symbol table, speakers, styles, mel statistics and the mel settings.
"""

from __future__ import annotations

import copy
import math
import os
import random
from pathlib import Path

import numpy as np
import torch

CHECKPOINT_FORMAT = "meiteilon-tts-1"
META_STATS_KEYS = ("mel_mean", "mel_std", "f0", "speakers", "styles", "emotional_styles", "f0_method")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_factor(step: int, warmup: int, max_steps: int, min_ratio: float) -> float:
    """Linear warm-up, then cosine decay to `min_ratio` of the peak rate."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


class EMA:
    """Exponential moving average of the weights. The averaged copy is the
    model used for validation, samples and export."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))  # short warm-up of the decay
        ema_p = [p for p in self.model.parameters()]
        cur_p = [p.detach() for p in model.parameters()]
        torch._foreach_lerp_(ema_p, cur_p, 1.0 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)

    def state_dict(self) -> dict:
        return self.model.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        self.model.load_state_dict(sd)


# ---------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------

def make_meta(stats: dict, tokenizer, mel_cfg) -> dict:
    from .frontend.tokenizer import ROLES
    meta = {k: stats[k] for k in META_STATS_KEYS if k in stats}
    meta.update({
        "format": CHECKPOINT_FORMAT,
        "tokenizer": tokenizer.mode,
        "symbols": list(tokenizer.symbols),
        "roles": list(ROLES),
        "mel": mel_cfg.to_dict(),
    })
    return meta


def save_checkpoint(path: str | Path, state: dict) -> None:
    """Atomic save: a crash (or a Colab disconnect) never leaves a broken file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=True)


def rotate_checkpoints(out_dir: str | Path, keep: int, pattern: str = "step_*.pt") -> None:
    files = sorted(Path(out_dir).glob(pattern))
    for p in files[: max(0, len(files) - keep)]:
        p.unlink(missing_ok=True)


def inference_state(ema_or_model_sd: dict, config: dict, meta: dict, step: int) -> dict:
    """A small checkpoint with averaged weights only (no optimizer state)."""
    return {"format": CHECKPOINT_FORMAT, "ema": ema_or_model_sd, "config": config, "meta": meta, "step": step}


def check_vocabulary(meta: dict) -> None:
    from .frontend.tokenizer import Tokenizer
    tok = Tokenizer(meta["tokenizer"])
    if list(tok.symbols) != list(meta["symbols"]):
        raise RuntimeError("the checkpoint was trained with a different symbol table than this code's tokenizer; "
                           "check out the code version it was trained with")


def resolve_path(path: str | None) -> str | None:
    """A path as given, or else relative to the repository (assets/... works from any folder)."""
    if not path or Path(path).exists():
        return path
    alt = Path(__file__).resolve().parents[1] / path
    return str(alt) if alt.exists() else path


def build_model(cfg, meta: dict):
    from .model.acoustic import MeiteiLonModel
    frame_ms = 1000.0 * meta["mel"]["hop_length"] / meta["mel"]["sample_rate"]
    return MeiteiLonModel(cfg.model, len(meta["symbols"]), len(meta["roles"]), len(meta["speakers"]),
                          len(meta["styles"]), frame_ms=frame_ms)


def load_model(path: str | Path, device="cpu", use_ema: bool = True):
    """Rebuild a model from a checkpoint -> (model in eval mode, Config, meta)."""
    from .config import Config
    ck = load_checkpoint(path)
    cfg = Config.from_dict(ck["config"])
    meta = ck["meta"]
    check_vocabulary(meta)
    model = build_model(cfg, meta)
    sd = ck.get("ema") if use_ema and ck.get("ema") is not None else ck["model"]
    model.load_state_dict(sd)
    return model.to(device).eval(), cfg, meta


def warm_start(model: torch.nn.Module, path: str | Path) -> dict:
    """Copy every parameter whose name and shape match (prefers EMA weights)."""
    ck = load_checkpoint(path)
    src = ck.get("ema") if ck.get("ema") is not None else ck["model"]
    own = model.state_dict()
    loaded = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(k for k, v in src.items() if k in own and own[k].shape != v.shape)
    model.load_state_dict(loaded, strict=False)
    return {"loaded": len(loaded), "total": len(own), "shape_mismatch": skipped,
            "new": sorted(k for k in own if k not in src), "source_meta": ck.get("meta", {})}


def denormalize_mel(mel: torch.Tensor, meta: dict) -> torch.Tensor:
    """Model output (per-bin standardized) -> natural-log mel for the vocoder."""
    mean = torch.tensor(meta["mel_mean"], dtype=mel.dtype, device=mel.device)[:, None]
    std = torch.tensor(meta["mel_std"], dtype=mel.dtype, device=mel.device)[:, None]
    return mel * std + mean


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
