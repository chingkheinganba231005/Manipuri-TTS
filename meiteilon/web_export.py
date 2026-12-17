"""Export MeiteiLon to ONNX, to synthesize in a web browser (ONNX Runtime Web).

    python -m meiteilon.web_export --ckpt runs/polish/meiteilon_polished.pt --out web_model/

The model is cut into four graphs, with the few steps between them done by the page:

  text.onnx     tokens, speaker, style, speed -> token durations (frames), phrase-aware token
                states, prior mean, global condition, the break class at each boundary
  (page)        T = sum of durations; the token of every frame
  prosody.onnx  token states, durations, frame -> token index, prosody noise -> prior mean and
                decoder condition per frame, the decoder's global condition (syllable contours
                sampled by the prosody flow and rendered to a log-F0 curve inside)
  flow.onnx     one Euler step of the mel decoder, with classifier-free guidance
                (run n_steps times by the page, from noise x temperature)
  (page)        mel x std + mean
  vocoder.onnx  BigVGAN-v2: natural-log mel -> waveform in [-1, 1]

Everything random is an input (the page draws it from a seeded generator), so every graph is
deterministic and checked here against PyTorch with the same noise (`check_parity`).
Weights are stored as float16 and used as float32: half the download, and the same output to
about 1e-3. meta.json holds what the page needs: speakers, styles, the tuned sampling settings,
the mel statistics and the token vocabulary.

Two of the model's helpers use operations ONNX lacks (a running maximum, searchsorted); the
export swaps in equivalent versions (`phrase_positions_onnx`, `render_contour_onnx`), which
tests check against the originals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibrate import synthesis_calibration, tuned_sampling
from .frontend.tokenizer import R_BREAK, RHYME_ROLES
from .model import acoustic as acoustic_mod
from .model import phrasing as phrasing_mod
from .model.decoder import sampling_defaults
from .model.phrasing import MAX_POS, boundary_mask, pause_holders
from .model.prosody import contour_positions, rhyme_spans, syllable_assignment

OPSET = 17
TOKEN_INPUTS = ("sym", "role", "sylpos", "tone_mark", "syl_idx", "word_idx")
FORMAT = "meiteilon-web-1"


# ---------------------------------------------------------------------------------
# ONNX-friendly equivalents of two helpers
# ---------------------------------------------------------------------------------

def phrase_positions_onnx(word_idx: torch.Tensor, strong: torch.Tensor, x_mask: torch.Tensor,
                          max_pos: int = MAX_POS) -> tuple[torch.Tensor, torch.Tensor]:
    """phrasing.phrase_positions without cummax: the running maxima are taken through an
    N x N triangle (N is a sentence's token count, a few hundred at most)."""
    is_word = (word_idx >= 0) & x_mask
    prev = F.pad(word_idx, (1, 0), value=-1)[:, :-1]
    nxt = F.pad(word_idx, (0, 1), value=-1)[:, 1:]
    first = is_word & (word_idx != prev)
    last = is_word & (word_idx != nxt)
    strong = strong & x_mask
    zero = torch.zeros_like(word_idx)
    begun = first.long().cumsum(1)
    ending = last.long().flip(1).cumsum(1).flip(1)
    ar = torch.arange(word_idx.shape[1], device=word_idx.device)
    upto = (ar[None, :] <= ar[:, None]).long()               # [i, j]: j <= i
    at_prev = (torch.where(strong, begun, zero)[:, None, :] * upto[None]).amax(-1)
    at_next = (torch.where(strong, ending, zero)[:, None, :] * upto.t()[None]).amax(-1)
    from_start = (begun - at_prev - 1).clamp(0, max_pos - 1) + 1
    from_end = (ending - at_next - 1).clamp(0, max_pos - 1) + 1
    return torch.where(is_word, from_start, zero), torch.where(is_word, from_end, zero)


def render_contour_onnx(points: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,
                        valid: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """prosody.render_contour without searchsorted; `frames` [T] = 0..T-1 as float (its
    length sets T, so T stays a dynamic dimension of the graph)."""
    B, S, P = points.shape
    pos = contour_positions(starts, ends, P)
    inf = 1e9
    pos = torch.where(valid[..., None], pos, torch.full_like(pos, inf)).reshape(B, S * P)
    val = points.reshape(B, S * P)
    pos, order = torch.sort(pos, dim=1)
    val = torch.gather(val, 1, order)
    n_valid = (pos < inf / 2).sum(1)
    fr = frames[None].expand(B, -1)
    right = (pos[:, None, :] < fr[:, :, None]).long().sum(-1)   # searchsorted(pos, frames), left side
    last = (n_valid - 1).clamp(min=0)[:, None]
    right = torch.minimum(right, last)
    left = torch.clamp(right - 1, min=0)
    p_l, p_r = torch.gather(pos, 1, left), torch.gather(pos, 1, right)
    v_l, v_r = torch.gather(val, 1, left), torch.gather(val, 1, right)
    span = (p_r - p_l).clamp(min=1e-6)
    w = ((fr - p_l) / span).clamp(0, 1)
    out = torch.where(fr >= p_r, v_r, v_l * (1 - w) + v_r * w)
    out = torch.where(fr <= p_l, v_l, out)
    return out * (n_valid > 0)[:, None].to(out.dtype)


def syllable_masks_onnx(role: torch.Tensor, syl_idx: torch.Tensor, n_syl, rhyme_roles=RHYME_ROLES):
    """prosody.syllable_masks for one unpadded sentence, without an in-place `|=`."""
    assign = syllable_assignment(syl_idx, n_syl)
    is_rhyme = role == rhyme_roles[0]
    for r in rhyme_roles[1:]:
        is_rhyme = is_rhyme | (role == r)
    assign_rhyme = assign * is_rhyme[:, None, :].float()
    return assign, assign_rhyme, assign.sum(-1) > 0


@contextmanager
def onnx_friendly():
    """Swap the model's phrase_positions for the ONNX-friendly one while exporting."""
    saved = (acoustic_mod.phrase_positions, phrasing_mod.phrase_positions)
    acoustic_mod.phrase_positions = phrasing_mod.phrase_positions = phrase_positions_onnx
    try:
        yield
    finally:
        acoustic_mod.phrase_positions, phrasing_mod.phrase_positions = saved


# ---------------------------------------------------------------------------------
# The four graphs
# ---------------------------------------------------------------------------------

def _check_supported(model) -> None:
    cfg = model.cfg
    if cfg.tokenizer != "parser" or model.breaks is None or model.prosody is None or model.prosody.mode != "flow":
        raise ValueError("the web export supports the full model: parser tokens, phrasing and the prosody flow")


class TextGraph(nn.Module):
    """tokens -> durations [1, N] (float frames), hp [1, N, d], mu_x [1, N, n_mels], g [1, d], breaks [1, N]."""

    def __init__(self, model, dur_scale: float = 1.0, break_bias: torch.Tensor | None = None):
        super().__init__()
        _check_supported(model)
        self.m = model
        self.dur_scale = float(dur_scale)
        n_breaks = len(model.cfg.break_ms) + 1
        bias = torch.zeros(2, n_breaks) if break_bias is None else break_bias.detach().float().cpu()
        self.register_buffer("break_bias", bias, persistent=False)
        self.frame_ms = model.frame_ms
        self.break_ms = [float(v) for v in model.cfg.break_ms]

    def forward(self, sym, role, sylpos, tone_mark, syl_idx, word_idx, speaker, style, length_scale):
        m = self.m
        tok = {"sym": sym, "role": role, "sylpos": sylpos, "tone_mark": tone_mark, "syl_idx": syl_idx,
               "word_idx": word_idx}
        x_mask = torch.ones_like(sym, dtype=torch.bool)
        g = m.global_cond(speaker, style)
        h, mu_x = m.encoder(tok, x_mask, g)
        bnd = boundary_mask(tok, x_mask)
        logits = m.breaks(h, x_mask, g)
        punct = (role == R_BREAK)[..., None]
        logits = logits + torch.where(punct, self.break_bias[1], self.break_bias[0])
        breaks = torch.where(bnd, logits.argmax(-1), torch.full_like(sym, -1))
        e = m.phrase(tok, x_mask, bnd, breaks)
        hp = h + e
        logw = m.duration(hp, x_mask, g)
        w = torch.exp(logw) * length_scale
        w = w * torch.where(pause_holders(tok, x_mask), torch.ones_like(w), torch.full_like(w, self.dur_scale))
        durations = torch.ceil(w)
        durations = phrasing_mod.snap_to_breaks(durations, breaks, self.frame_ms, self.break_ms)
        durations = durations.clamp(min=1)
        return durations, hp, mu_x, g, breaks


class ProsodyGraph(nn.Module):
    """-> mu_y [1, n_mels, T], c [1, cond, T], g_dec [1, d], tones [1, S], contours [1, S, P], lf0 [1, T].

    noise [1, S, P]: standard normal noise times the prosody temperature (S = syllables);
    frame_token [T]: the token of every frame; frames [T]: 0..T-1 as float."""

    def __init__(self, model, quality: int = 0, prosody_steps: int = 10):
        super().__init__()
        _check_supported(model)
        self.m = model
        self.steps = int(prosody_steps)
        self.quality = int(quality) if model.quality is not None else None

    def forward(self, hp, mu_x, g, role, syl_idx, durations, frame_token, frames, noise):
        m, pr = self.m, self.m.prosody
        S = noise.shape[1]
        assign, assign_rhyme, syl_mask = syllable_masks_onnx(role, syl_idx, S)
        starts, ends = rhyme_spans(durations, assign_rhyme)
        s = pr.syllable_states(hp, g, assign, assign_rhyme, syl_mask)
        cond, logits = pr._with_tone(s, None, syl_mask)
        tones = logits.argmax(-1) if logits is not None else torch.zeros_like(syl_mask, dtype=torch.long)
        x = noise
        ts = torch.linspace(0, 1, self.steps + 1)
        for i in range(self.steps):
            t = ts[i].reshape(1).expand(x.shape[0])
            x = x + (ts[i + 1] - ts[i]) * pr.flow(x, t, cond, syl_mask)
        contours = x * syl_mask[..., None]
        lf0 = render_contour_onnx(contours, starts, ends, syl_mask, frames)
        h_y = hp[:, frame_token]
        mu_y = mu_x[:, frame_token].transpose(1, 2)
        c = m._frame_condition(h_y, lf0)
        if self.quality is None:
            g_dec = g
        else:
            g_dec = g + m.quality.weight[self.quality][None]
        return mu_y, c, g_dec, tones, contours, lf0


class FlowGraph(nn.Module):
    """One Euler step of the mel decoder with classifier-free guidance:
    x [1, n_mels, T] -> x + dt * (v_c + w (v_c - v_u))."""

    def __init__(self, model):
        super().__init__()
        self.est = model.decoder.estimator

    def forward(self, x, mu, c, g, t, dt, w):
        mask = torch.ones_like(x[:, 0, :], dtype=torch.bool)
        v = self.est(torch.cat([x, x]), torch.cat([mask, mask]), torch.cat([mu, torch.zeros_like(mu)]),
                     torch.cat([c, torch.zeros_like(c)]), torch.cat([t, t]), torch.cat([g, g]))
        v_c, v_u = v[:1], v[1:]
        return x + dt * (v_c + w * (v_c - v_u))


def _fixed_channel_forward(module: nn.Module, channels: int) -> None:
    """BigVGAN's anti-aliased resamplers expand their filter to the input's channel count, read from
    the input's shape; traced, that makes a kernel of unknown shape. Fix the count instead."""
    import types
    kind = type(module).__name__

    if kind == "UpSample1d":
        # The transposed convolution (stride s, K taps) as s interleaved phases of K / s taps each, one
        # depthwise convolution with s outputs per channel: the same numbers, and grouped transposed
        # convolutions are slow in ONNX Runtime (60% of the vocoder's time on a CPU).
        s_, K = module.stride, module.filter.shape[-1]
        assert K % s_ == 0
        taps = K // s_
        f = module.filter.reshape(-1)
        phases = torch.stack([f[torch.arange(taps - 1, -1, -1) * s_ + r] for r in range(s_)])   # [s, taps]
        module.register_buffer("phase_filter", phases[:, None, :].repeat(channels, 1, 1), persistent=False)

        def forward(self, x):
            x = F.pad(x, (self.pad, self.pad), mode="replicate")
            y = F.conv1d(F.pad(x, (taps - 1, taps - 1)), self.phase_filter, groups=channels)  # [B, C * s, L]
            y = y.reshape(y.shape[0], channels, s_, -1).transpose(2, 3).reshape(y.shape[0], channels, -1)
            return self.ratio * y[..., self.pad_left: -self.pad_right]
    else:  # LowPassFilter1d
        def forward(self, x):
            if self.padding:
                x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
            return F.conv1d(x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)
    module.forward = types.MethodType(forward, module)


def prepare_bigvgan(net: nn.Module, n_mels: int) -> nn.Module:
    """Record the channel count every resampler sees (one eager pass), then fix it (see above)."""
    seen, hooks = {}, []
    for mod in net.modules():
        if type(mod).__name__ in ("UpSample1d", "LowPassFilter1d"):
            hooks.append(mod.register_forward_pre_hook(lambda m, a: seen.__setitem__(m, int(a[0].shape[1]))))
    with torch.no_grad():
        net(torch.zeros(1, n_mels, 8))
    for h in hooks:
        h.remove()
    for mod, ch in seen.items():
        _fixed_channel_forward(mod, ch)
    return net


class VocoderGraph(nn.Module):
    """[1, n_mels, T] natural-log mel -> [1, T * hop] waveform in [-1, 1]."""

    def __init__(self, net, n_mels: int = 100):
        super().__init__()
        self.net = prepare_bigvgan(net, n_mels)

    def forward(self, mel):
        return self.net(mel).squeeze(1).clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------------
# Example inputs, export, float16 storage
# ---------------------------------------------------------------------------------

def token_tensors(tokenizer, norm) -> dict[str, torch.Tensor]:
    ts = tokenizer(norm)
    return {k: torch.from_numpy(np.asarray(v, dtype=np.int64))[None] for k, v in ts.as_dict().items()
            if k in TOKEN_INPUTS}, ts


def frame_index(durations: torch.Tensor) -> torch.Tensor:
    """[1, N] float durations -> [T] the token of every frame."""
    d = durations[0].round().long()
    return torch.repeat_interleave(torch.arange(d.shape[0]), d)


def _export(module: nn.Module, args: tuple, path: Path, inputs: list[str], outputs: list[str],
            dynamic: dict[str, dict[int, str]]) -> None:
    module.eval()
    with torch.no_grad(), onnx_friendly():
        torch.onnx.export(module, args, str(path), input_names=inputs, output_names=outputs,
                          dynamic_axes=dynamic, opset_version=OPSET, dynamo=False, do_constant_folding=True)


def store_float16(path: Path, min_elements: int = 16) -> dict:
    """Store the float32 weights of an ONNX file as float16, each cast back to float32 by a
    Cast node (folded away when a session loads it). -> sizes before and after."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    model = onnx.load(str(path))
    before = path.stat().st_size
    graph = model.graph
    casts, keep = [], []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elements:
            arr = numpy_helper.to_array(init)
            if np.abs(arr).max(initial=0.0) > 65000:  # would overflow float16: keep as it is
                keep.append(init)
                continue
            half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__f16")
            keep.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            keep.append(init)
    del graph.initializer[:]
    graph.initializer.extend(keep)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    onnx.save(model, str(path))
    return {"bytes_float32": before, "bytes": path.stat().st_size}


def load_vocoder_net(source: str | None, generator: str | None):
    from .vocoder import BIGVGAN_REPO, Vocoder
    voc = Vocoder(source or BIGVGAN_REPO, generator, device="cpu")
    return voc.net.eval(), voc


def export_all(ckpt: str | Path, out: str | Path, vocoder_source: str | None = None,
               vocoder_generator: str | None = None, sample_text: str = "ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫",
               float16: bool = True, with_vocoder: bool = True) -> dict:
    """Write text/prosody/flow(/vocoder).onnx and meta.json to `out`. -> the meta written."""
    from .frontend.normalize import normalize_text
    from .frontend.tokenizer import Tokenizer
    from .utils import load_model
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model, cfg, meta = load_model(ckpt, "cpu")
    _check_supported(model)
    calib = synthesis_calibration(meta)
    sampling = {**sampling_defaults(cfg.model.cfm_cond_drop), **tuned_sampling(meta)}
    quality = int(sampling.get("quality", 0)) if model.quality is not None else 0
    text_g = TextGraph(model, calib.get("dur_scale", 1.0), calib.get("break_bias"))
    pros_g = ProsodyGraph(model, quality)
    flow_g = FlowGraph(model)

    tokenizer = Tokenizer(meta["tokenizer"])
    tok, ts = token_tensors(tokenizer, normalize_text(sample_text))
    spk, sty = torch.tensor([0]), torch.tensor([0])
    one = torch.tensor([1.0])
    targs = tuple(tok[k] for k in TOKEN_INPUTS) + (spk, sty, one)
    n = {1: "N"}
    _export(text_g, targs, out / "text.onnx", list(TOKEN_INPUTS) + ["speaker", "style", "length_scale"],
            ["durations", "hp", "mu_x", "g", "breaks"], {k: n for k in TOKEN_INPUTS} | {
                "durations": n, "hp": n, "mu_x": n, "breaks": n})
    with torch.no_grad(), onnx_friendly():
        durations, hp, mu_x, g, breaks = text_g(*targs)
    idx = frame_index(durations)
    T = int(idx.shape[0])
    S = max(int(ts.n_syllables), 1)
    noise = torch.randn(1, S, cfg.model.n_points)
    pargs = (hp, mu_x, g, tok["role"], tok["syl_idx"], durations, idx, torch.arange(T, dtype=torch.float32), noise)
    _export(pros_g, pargs, out / "prosody.onnx",
            ["hp", "mu_x", "g", "role", "syl_idx", "durations", "frame_token", "frames", "noise"],
            ["mu_y", "c", "g_dec", "tones", "contours", "lf0"],
            {"hp": n, "mu_x": n, "role": n, "syl_idx": n, "durations": n, "frame_token": {0: "T"},
             "frames": {0: "T"}, "noise": {1: "S"}, "mu_y": {2: "T"}, "c": {2: "T"}, "tones": {1: "S"},
             "contours": {1: "S"}, "lf0": {1: "T"}})
    with torch.no_grad():
        mu_y, c, g_dec, *_ = pros_g(*pargs)
    fargs = (torch.randn_like(mu_y), mu_y, c, g_dec, torch.tensor([0.25]), torch.tensor([1 / 32]),
             torch.tensor([1.5]))
    tdim = {2: "T"}
    _export(flow_g, fargs, out / "flow.onnx", ["x", "mu", "c", "g", "t", "dt", "w"], ["x_next"],
            {"x": tdim, "mu": tdim, "c": tdim, "x_next": tdim})
    files = ["text.onnx", "prosody.onnx", "flow.onnx"]
    voc = None
    if with_vocoder:
        net, voc = load_vocoder_net(vocoder_source, vocoder_generator)
        mel = torch.randn(1, cfg.model.n_mels, 40) - 5.0
        _export(VocoderGraph(net, cfg.model.n_mels), (mel,), out / "vocoder.onnx", ["mel"], ["wav"],
                {"mel": {2: "T"}, "wav": {1: "L"}})
        files.append("vocoder.onnx")
    sizes = {}
    for f in files:
        sizes[f] = store_float16(out / f) if float16 else {"bytes": (out / f).stat().st_size}
        sizes[f]["sha256"] = hashlib.sha256((out / f).read_bytes()).hexdigest()

    web_meta = {
        "format": FORMAT,
        "speakers": list(meta["speakers"]),
        "styles": list(meta["styles"]),
        "sample_rate": int(meta["mel"]["sample_rate"]),
        "hop_length": int(meta["mel"]["hop_length"]),
        "n_mels": int(cfg.model.n_mels),
        "n_points": int(cfg.model.n_points),
        "mel_mean": [float(v) for v in meta["mel_mean"]],
        "mel_std": [float(v) for v in meta["mel_std"]],
        "symbols": list(meta["symbols"]),
        "roles": list(meta["roles"]),
        "break_names": list(phrasing_mod.break_names(len(cfg.model.break_ms) + 1)),
        "sampling": {"temperature": float(sampling["temperature"]), "guidance": float(sampling["guidance"]),
                     "sway": float(sampling.get("sway", 0.0)), "quality": quality,
                     "prosody_temperature": 0.8, "prosody_steps": pros_g.steps, "n_steps": 32,
                     "seed": 1234},
        "calibration": {"dur_scale": float(calib.get("dur_scale", 1.0)),
                        "break_bias": None if calib.get("break_bias") is None
                        else calib["break_bias"].tolist()},
        "files": sizes,
        "vocoder": None if voc is None else voc.source,
    }
    (out / "meta.json").write_text(json.dumps(web_meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return web_meta


# ---------------------------------------------------------------------------------
# Running the graphs (Python reference of what the page does) and parity with PyTorch
# ---------------------------------------------------------------------------------

class OnnxPipeline:
    """The page's pipeline in Python, on onnxruntime: used to check an export end to end."""

    def __init__(self, folder: str | Path, threads: int = 0, vocoder: bool = True):
        import onnxruntime as ort
        folder = Path(folder)
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        names = ["text", "prosody", "flow"] + (["vocoder"] if vocoder and (folder / "vocoder.onnx").exists() else [])
        self.sess = {k: ort.InferenceSession(str(folder / f"{k}.onnx"), opt, providers=["CPUExecutionProvider"])
                     for k in names}

    def run(self, name: str, feeds: dict) -> list[np.ndarray]:
        """Run one graph; inputs a graph does not use (pruned at export) are left out."""
        sess = self.sess[name]
        return sess.run(None, {i.name: feeds[i.name] for i in sess.get_inputs()})

    def time_grid(self, n_steps: int, sway: float) -> np.ndarray:
        u = torch.linspace(0, 1, n_steps + 1)
        if sway:
            u = u + sway * (torch.cos(0.5 * math.pi * u) - 1 + u)
        return u.numpy().astype(np.float32)

    def sentence(self, tok: dict[str, np.ndarray], speaker: int, style: int, prosody_noise: np.ndarray,
                 mel_noise_fn, n_steps: int | None = None, length_scale: float = 1.0, vocode: bool = True) -> dict:
        """tok: int64 [1, N] arrays; prosody_noise: standard normal [1, S, P];
        mel_noise_fn(T) -> standard normal [1, n_mels, T]."""
        s = self.meta["sampling"]
        n_steps = n_steps or s["n_steps"]
        ins = {k: tok[k] for k in TOKEN_INPUTS}
        ins |= {"speaker": np.array([speaker], np.int64), "style": np.array([style], np.int64),
                "length_scale": np.array([length_scale], np.float32)}
        durations, hp, mu_x, g, breaks = self.run("text", ins)
        d = np.rint(durations[0]).astype(np.int64)
        idx = np.repeat(np.arange(len(d)), d)
        T = len(idx)
        noise = (prosody_noise * s["prosody_temperature"]).astype(np.float32)
        mu_y, c, g_dec, tones, contours, lf0 = self.run("prosody", {
            "hp": hp, "mu_x": mu_x, "g": g, "role": tok["role"], "syl_idx": tok["syl_idx"],
            "durations": durations, "frame_token": idx.astype(np.int64),
            "frames": np.arange(T, dtype=np.float32), "noise": noise})
        x = (mel_noise_fn(T) * s["temperature"]).astype(np.float32)
        ts = self.time_grid(n_steps, s["sway"])
        w = np.array([s["guidance"]], np.float32)
        for i in range(n_steps):
            x = self.sess["flow"].run(None, {"x": x, "mu": mu_y, "c": c, "g": g_dec, "t": ts[i:i + 1],
                                             "dt": (ts[i + 1:i + 2] - ts[i:i + 1]), "w": w})[0]
        mel = x[0]
        log_mel = mel * np.asarray(self.meta["mel_std"], np.float32)[:, None] + \
            np.asarray(self.meta["mel_mean"], np.float32)[:, None]
        out = {"durations": durations, "breaks": breaks, "tones": tones, "contours": contours, "lf0": lf0,
               "mel": mel, "log_mel": log_mel}
        if vocode and "vocoder" in self.sess:
            out["wav"] = self.sess["vocoder"].run(None, {"mel": log_mel[None].astype(np.float32)})[0][0]
        return out


def check_parity(ckpt: str | Path, folder: str | Path, texts: list[str], n_steps: int = 32, seed: int = 1234,
                 vocoder_source: str | None = None, vocoder_generator: str | None = None) -> list[dict]:
    """Synthesize each text with PyTorch (MeiteiLonModel.synthesize) and with the exported graphs from
    the same noise. -> per sentence: duration match, tone match, max mel and waveform differences."""
    from .frontend.normalize import normalize_text
    from .frontend.tokenizer import Tokenizer
    from .synthesize import split_sentences
    from .utils import denormalize_mel, load_model
    model, cfg, meta = load_model(ckpt, "cpu")
    pipe = OnnxPipeline(folder)
    s = pipe.meta["sampling"]
    calib = synthesis_calibration(meta)
    tokenizer = Tokenizer(meta["tokenizer"])
    voc = None
    if "vocoder" in pipe.sess:
        _, voc = load_vocoder_net(vocoder_source, vocoder_generator)
    rows = []
    for text in texts:
        for sent, _ in split_sentences(normalize_text(text)):
            tok, ts = token_tensors(tokenizer, sent)
            S = max(int(ts.n_syllables), 1)
            torch.manual_seed(seed)
            with torch.no_grad():
                ref = model.synthesize(tok, torch.tensor([len(ts)]), torch.tensor([0]), torch.tensor([0]),
                                       n_syllables=torch.tensor([ts.n_syllables]), n_steps=n_steps,
                                       temperature=s["temperature"], prosody_temperature=s["prosody_temperature"],
                                       guidance=s["guidance"], sway=s["sway"], quality=s["quality"], **calib)
            # the same draws as synthesize made: prosody noise first, then the mel noise
            torch.manual_seed(seed)
            pn = torch.randn(1, S, cfg.model.n_points)
            T_ref = int(ref["y_lengths"][0])
            # the same call as synthesize's randn_like(mu), on a tensor of mu's (transposed) layout
            mel_noise = torch.randn_like(torch.empty(1, T_ref, cfg.model.n_mels).transpose(1, 2)).contiguous()
            o = pipe.sentence({k: v.numpy() for k, v in tok.items()}, 0, 0, pn.numpy(),
                              lambda T: mel_noise.numpy() if T == T_ref else np.random.randn(1, cfg.model.n_mels, T),
                              n_steps=n_steps, vocode=voc is not None)
            row = {"text": sent.to_string(), "T": T_ref,
                   "durations_equal": bool(np.array_equal(o["durations"][0], ref["durations"][0].numpy())),
                   "tones_equal": bool(np.array_equal(o["tones"][0], ref["tones"][0].numpy())),
                   "breaks_equal": bool(np.array_equal(o["breaks"][0], ref["breaks"][0].numpy())),
                   "lf0_max_diff": float(np.abs(o["lf0"][0] - ref["lf0_frames"][0].numpy()).max()),
                   "mel_max_diff": float(np.abs(o["mel"] - ref["mel"][0].numpy()).max()) if o["mel"].shape[1] == T_ref
                   else float("inf")}
            if voc is not None and np.isfinite(row["mel_max_diff"]):
                wav_ref = voc(denormalize_mel(ref["mel"][0], meta)[None])[0].numpy()
                row["wav_max_diff"] = float(np.abs(o["wav"] - wav_ref).max())
                row["wav_snr_db"] = float(10 * np.log10((wav_ref ** 2).sum() / max(((o["wav"] - wav_ref) ** 2).sum(), 1e-20)))
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="exported MeiteiLon checkpoint (calibrated)")
    ap.add_argument("--out", required=True, help="folder for the .onnx files and meta.json")
    ap.add_argument("--vocoder", default=None, help="BigVGAN folder or HF repo (default: NVIDIA's 24 kHz model)")
    ap.add_argument("--vocoder_generator", default=None, help="a fine-tuned BigVGAN generator")
    ap.add_argument("--no_vocoder", action="store_true")
    ap.add_argument("--float32", action="store_true", help="keep float32 weights (twice the size)")
    ap.add_argument("--check", nargs="*", default=None, help="texts to check against PyTorch after export")
    args = ap.parse_args()
    meta = export_all(args.ckpt, args.out, args.vocoder, args.vocoder_generator, float16=not args.float32,
                      with_vocoder=not args.no_vocoder)
    total = sum(v["bytes"] for v in meta["files"].values())
    print(json.dumps({k: v["bytes"] for k, v in meta["files"].items()}), f"total {total / 1e6:.1f} MB")
    if args.check is not None:
        texts = args.check or ["ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫", "ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯑꯐꯕ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫"]
        for row in check_parity(args.ckpt, args.out, texts, vocoder_source=args.vocoder,
                                vocoder_generator=args.vocoder_generator):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
