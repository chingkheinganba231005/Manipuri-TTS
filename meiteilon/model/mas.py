"""Monotonic Alignment Search (Glow-TTS) and duration -> alignment helpers.

MAS finds, for every utterance, the monotonic hard alignment between text tokens
and mel frames that maximizes the likelihood of the frames under the encoder's
per-token prior. Every token receives at least one frame. It replaces the
external forced aligner of the v2 notebook: alignment is learned jointly with
the acoustic model and needs no labels.
"""

from __future__ import annotations

import numpy as np
import torch

try:
    import numba

    @numba.njit(cache=True)
    def _mas_one(value, t_x, t_y, path):
        neg = -1e9
        for y in range(t_y):
            for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
                v_cur = neg if x == y else value[x, y - 1]
                if x == 0:
                    v_prev = 0.0 if y == 0 else neg
                else:
                    v_prev = value[x - 1, y - 1]
                value[x, y] += max(v_cur, v_prev)
        index = t_x - 1
        for y in range(t_y - 1, -1, -1):
            path[index, y] = 1
            if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
                index -= 1

    @numba.njit(parallel=True, cache=True)
    def _mas_batch(values, t_xs, t_ys, paths):
        for b in numba.prange(values.shape[0]):
            _mas_one(values[b], t_xs[b], t_ys[b], paths[b])

    HAS_NUMBA = True
except Exception:  # pragma: no cover - numba missing
    HAS_NUMBA = False


@torch.no_grad()
def maximum_path(value: torch.Tensor, mask: torch.Tensor, backend: str = "auto") -> torch.Tensor:
    """value, mask: [B, N, T] (log-likelihood, valid cells). Returns a 0/1 path."""
    if backend == "auto":
        backend = "numba" if HAS_NUMBA else "torch"
    if backend == "numba":
        v = (value * mask).float().cpu().numpy().astype(np.float32)
        t_x = mask[:, :, 0].sum(1).long().cpu().numpy().astype(np.int64)
        t_y = mask[:, 0, :].sum(1).long().cpu().numpy().astype(np.int64)
        path = np.zeros(v.shape, dtype=np.int32)
        _mas_batch(v, t_x, t_y, path)
        return torch.from_numpy(path).to(device=value.device, dtype=value.dtype)
    return _maximum_path_torch(value, mask)


def _maximum_path_torch(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pure PyTorch MAS (vectorized over batch and tokens, loops over frames)."""
    B, N, T = value.shape
    neg = -1e9
    v = (value * mask).float()
    acc = torch.full_like(v, neg)
    acc[:, 0, 0] = v[:, 0, 0]
    pad = torch.full((B, 1), neg, device=v.device)
    for y in range(1, T):
        stay = acc[:, :, y - 1]
        adv = torch.cat([pad, acc[:, :-1, y - 1]], dim=1)
        acc[:, :, y] = torch.maximum(stay, adv) + v[:, :, y]
    t_x = mask[:, :, 0].sum(1).long()
    t_y = mask[:, 0, :].sum(1).long()
    path = torch.zeros_like(v)
    index = t_x - 1
    ar = torch.arange(B, device=v.device)
    for y in range(T - 1, -1, -1):
        active = y < t_y
        path[ar[active], index[active], y] = 1
        if y == 0:
            break
        prev_idx = (index - 1).clamp(min=0)
        move = (index != 0) & ((index == y) | (acc[ar, index, y - 1] < acc[ar, prev_idx, y - 1]))
        index = torch.where(active & move, index - 1, index)
    return path.to(value.dtype)


def generate_path(duration: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Integer durations [B, N] + mask [B, N, T] -> alignment [B, N, T]."""
    B, N, T = mask.shape
    cum = torch.cumsum(duration, dim=1)
    frames = torch.arange(T, device=duration.device)[None, None, :]
    path = (frames < cum[..., None]).float()
    path = path - torch.nn.functional.pad(path, (0, 0, 1, 0))[:, :-1]
    return path * mask
