"""Audio features: loading, trimming, mel spectrograms and F0.

The mel spectrogram reproduces BigVGAN-v2's `mel_spectrogram` exactly
(librosa slaney filterbank, reflect padding of (n_fft - hop) / 2, no centering,
magnitude with 1e-9 floor, natural log clamped at 1e-5). Any difference here
would make the pretrained vocoder produce noise, so tests compare the two.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class MelConfig:
    # Defaults match nvidia/bigvgan_v2_24khz_100band_256x.
    sample_rate: int = 24000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 100
    fmin: float = 0.0
    fmax: float | None = None

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_bigvgan(cls, h: dict) -> "MelConfig":
        return cls(h["sampling_rate"], h["n_fft"], h["hop_size"], h["win_size"],
                   h["num_mels"], h["fmin"], h["fmax"])


_MEL_CACHE: dict = {}


def _mel_basis(cfg: MelConfig, device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (cfg, str(device))
    if key not in _MEL_CACHE:
        from librosa.filters import mel as librosa_mel_fn
        basis = librosa_mel_fn(sr=cfg.sample_rate, n_fft=cfg.n_fft, n_mels=cfg.n_mels,
                               fmin=cfg.fmin, fmax=cfg.fmax)
        _MEL_CACHE[key] = (torch.from_numpy(basis).float().to(device),
                           torch.hann_window(cfg.win_length).to(device))
    return _MEL_CACHE[key]


def mel_spectrogram(wav: torch.Tensor, cfg: MelConfig = MelConfig()) -> torch.Tensor:
    """wav: [T] or [B, T] in [-1, 1] -> log-mel [B, n_mels, frames]."""
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    basis, window = _mel_basis(cfg, wav.device)
    pad = (cfg.n_fft - cfg.hop_length) // 2
    wav = torch.nn.functional.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(wav, cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length,
                      window=window, center=False, pad_mode="reflect", normalized=False,
                      onesided=True, return_complex=True)
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    mel = torch.matmul(basis, spec)
    return torch.log(torch.clamp(mel, min=1e-5))


def n_frames(n_samples: int, cfg: MelConfig = MelConfig()) -> int:
    pad = (cfg.n_fft - cfg.hop_length) // 2
    return (n_samples + 2 * pad - cfg.n_fft) // cfg.hop_length + 1


# ---------------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------------

def decode_audio(data: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return wav.mean(axis=1), sr


def resample(wav: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return wav.astype(np.float32)
    import soxr
    return soxr.resample(wav, sr, target_sr, quality="HQ").astype(np.float32)


def trim_edges(wav: np.ndarray, sr: int, top_db: float = 40.0, keep: float = 0.08) -> np.ndarray:
    """Remove leading/trailing silence only; internal pauses are kept because
    they carry rhythm and phrasing. `keep` seconds of margin are left in place."""
    import librosa
    if len(wav) < 2048:
        return wav
    _, (start, end) = librosa.effects.trim(wav, top_db=top_db, frame_length=1024, hop_length=256)
    margin = int(keep * sr)
    return wav[max(0, start - margin): min(len(wav), end + margin)]


def guard_clipping(wav: np.ndarray, peak: float = 0.99) -> np.ndarray:
    m = float(np.abs(wav).max()) if len(wav) else 0.0
    return wav * (peak / m) if m > peak else wav


# ---------------------------------------------------------------------------------
# F0
# ---------------------------------------------------------------------------------

F0_METHODS = ("praat", "harvest", "dio")
# Pitch search range per speaker (Hz): a range fitted to the voice avoids most
# octave errors. Unknown speakers get the wide default.
F0_RANGES = {"F": (90.0, 700.0), "M": (55.0, 500.0)}
DEFAULT_F0_RANGE = (60.0, 700.0)


def f0_range(speaker: str | None) -> tuple[float, float]:
    return F0_RANGES.get(str(speaker).upper(), DEFAULT_F0_RANGE) if speaker is not None else DEFAULT_F0_RANGE


def _praat_f0(x: np.ndarray, sr: int, period_s: float, f0_floor: float, f0_ceil: float):
    import parselmouth
    try:
        pitch = parselmouth.Sound(x, sampling_frequency=sr).to_pitch_ac(
            time_step=period_s, pitch_floor=f0_floor, pitch_ceiling=f0_ceil)
    except parselmouth.PraatError:  # shorter than one analysis window
        return np.zeros(0), np.zeros(0)
    return pitch.selected_array["frequency"].astype(np.float64), np.asarray(pitch.xs(), dtype=np.float64)


def extract_f0(wav: np.ndarray, cfg: MelConfig = MelConfig(), f0_floor: float = 60.0,
               f0_ceil: float = 700.0, method: str = "praat") -> np.ndarray:
    """F0 in Hz on the mel frame grid (0 = unvoiced). Length = n_frames(len(wav)).

    "praat" (autocorrelation, Boersma 1993; the usual tool in tone phonetics)
    is about 100x faster than "harvest" (WORLD) and agrees with it to about a
    cent on voiced frames; it is more conservative about voicing. Use the same
    method everywhere: it is recorded in stats.json and checkpoints."""
    x = np.ascontiguousarray(wav, dtype=np.float64)
    period_s = cfg.hop_length / cfg.sample_rate
    if method == "praat":
        f0, t = _praat_f0(x, cfg.sample_rate, period_s, f0_floor, f0_ceil)
    elif method == "harvest":
        import pyworld as pw
        f0, t = pw.harvest(x, cfg.sample_rate, f0_floor=f0_floor, f0_ceil=f0_ceil, frame_period=1000 * period_s)
    elif method == "dio":
        import pyworld as pw
        f0, t = pw.dio(x, cfg.sample_rate, f0_floor=f0_floor, f0_ceil=f0_ceil, frame_period=1000 * period_s)
        f0 = pw.stonemask(x, f0, t, cfg.sample_rate)
    else:
        raise ValueError(f"unknown F0 method {method!r}; choose from {F0_METHODS}")
    # Mel frame k is centred at sample k*hop + n_fft/2 - pad.
    pad = (cfg.n_fft - cfg.hop_length) // 2
    T = n_frames(len(wav), cfg)
    centers = (np.arange(T) * cfg.hop_length + cfg.n_fft / 2 - pad) / cfg.sample_rate
    voiced = f0 > 0
    if voiced.sum() < 2:
        return np.zeros(T, dtype=np.float32)
    lf0 = np.interp(centers, t[voiced], np.log(f0[voiced]))
    near = np.clip(np.searchsorted(t, centers), 0, len(t) - 1)
    prev = np.clip(near - 1, 0, len(t) - 1)
    near = np.where(np.abs(t[prev] - centers) < np.abs(t[near] - centers), prev, near)
    out = np.where(voiced[near], np.exp(lf0), 0.0)
    return out.astype(np.float32)


def interpolate_lf0(f0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log-F0 with unvoiced frames filled by linear interpolation, plus the mask."""
    vuv = f0 > 0
    lf0 = np.zeros_like(f0, dtype=np.float32)
    if vuv.sum() == 0:
        return lf0, vuv
    idx = np.arange(len(f0))
    lf0[:] = np.interp(idx, idx[vuv], np.log(f0[vuv]))
    return lf0, vuv
