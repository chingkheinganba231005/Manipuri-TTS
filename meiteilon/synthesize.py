"""Text-to-speech inference for Meitei Mayek text.

    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text "ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫" --out hello.wav
    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text_file lines.txt --out_dir wavs/ --speaker M
    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --list        # speakers and styles
    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text "..." --explain   # syllables, tones, gaps
    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text "..." --breaks "1:long,2:none"

From Python:
    from meiteilon.synthesize import MeiteiLonTTS
    tts = MeiteiLonTTS("runs/E_full/best.pt")
    wav, sr = tts("ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫", speaker="F")
    wav, sr = tts("ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫", breaks={0: "short"})   # a pause after word 0

Long input is split into sentences at sentence-final punctuation (and very long
sentences at commas); each part is synthesized separately and joined with a
short pause.

Gaps between words: the model predicts for every space whether the words are
joined (none), separated by a short pause or by a long one. `breaks` forces
the gap after chosen words, by word number (counted from 0 over the whole
text, as --explain shows them); `break_temperature` > 0 samples the gaps
instead of taking the most likely ones, which varies the phrasing.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .calibrate import synthesis_calibration, tuned_sampling
from .data.dataset import TOKEN_KEYS
from .frontend.normalize import Chunk, NormalizedText, normalize_text
from .frontend.tokenizer import ROLES, Tokenizer
from .model.decoder import DEFAULT_GUIDANCE, DEFAULT_SWAY, DEFAULT_TEMPERATURE, sampling_defaults
from .model.phrasing import break_names, word_boundary_tokens
from .utils import default_device, denormalize_mel, load_model

SENTENCE_PAUSE = {"major": 0.30, "question": 0.35, "exclaim": 0.35}  # seconds after a sentence
MINOR_SPLIT_PAUSE = 0.15
MAX_WORDS = 30          # sentences longer than this are split at commas
NEUTRAL_STYLE_PREFERENCE = ("NEWS", "BOOK", "WIKI", "CONV", "NEUTRAL", "NONE")


def split_sentences(norm: NormalizedText, max_words: int = MAX_WORDS) -> list[tuple[NormalizedText, float]]:
    """-> [(sentence, pause after in seconds)]."""
    sentences: list[list[Chunk]] = []
    cur: list[Chunk] = []
    for ch in norm.chunks:
        cur.append(ch)
        if ch.kind == "break" and ch.text in SENTENCE_PAUSE:
            sentences.append(cur)
            cur = []
    if any(c.kind == "word" for c in cur):
        sentences.append(cur + [Chunk("break", "major")])
    out: list[tuple[NormalizedText, float]] = []
    for sent in sentences:
        pause = SENTENCE_PAUSE.get(sent[-1].text, 0.3) if sent[-1].kind == "break" else 0.3
        parts: list[list[Chunk]] = [[]]
        n_words = 0
        for ch in sent:
            parts[-1].append(ch)
            n_words += ch.kind == "word"
            if ch.kind == "break" and ch.text == "minor" and n_words >= max_words:
                parts.append([])
                n_words = 0
        parts = [p for p in parts if any(c.kind == "word" for c in p)]
        for j, p in enumerate(parts):
            last = j == len(parts) - 1
            out.append((NormalizedText(p, Counter()), pause if last else MINOR_SPLIT_PAUSE))
    return out


def parse_breaks(breaks, n_words: int, names: tuple[str, ...]) -> list[int] | None:
    """{word: class} or [class per word] -> [class per word], -1 = predicted.
    A class is an index or a name ("none", "short", "long"); None means predicted."""
    if breaks is None:
        return None
    if not names:
        raise ValueError("this model was trained without phrasing (model.phrasing=false): breaks can't be set")
    if isinstance(breaks, str):  # "3:long,5:none"
        items = [b.split(":") for b in breaks.replace(" ", "").split(",") if b]
        if any(len(it) != 2 for it in items):
            raise ValueError(f"breaks must look like '3:long,5:none', got {breaks!r}")
        breaks = {int(w): c for w, c in items}
    if isinstance(breaks, dict):
        if any(not 0 <= int(w) < n_words for w in breaks):
            raise ValueError(f"break word numbers must be in 0..{n_words - 1}: {sorted(breaks)}")
        breaks = [breaks.get(w, breaks.get(str(w))) for w in range(n_words)]
    if len(breaks) > n_words:
        raise ValueError(f"{len(breaks)} breaks given for {n_words} words")
    out = []
    for c in list(breaks) + [None] * (n_words - len(breaks)):
        if c is None or (not isinstance(c, str) and int(c) < 0):
            out.append(-1)
        elif isinstance(c, str) and not c.lstrip("-").isdigit():
            if c not in names:
                raise ValueError(f"unknown break class {c!r}; choose from {names}")
            out.append(names.index(c))
        elif int(c) >= len(names):
            raise ValueError(f"break class {c} out of range; this model has {names}")
        else:
            out.append(max(int(c), -1))
    return out



class MeiteiLonTTS:
    def __init__(self, checkpoint: str | Path, vocoder: str | None = "nvidia/bigvgan_v2_24khz_100band_256x",
                 vocoder_generator: str | None = None, device: str | None = None):
        self.device = torch.device(device) if device else default_device()
        self.model, self.cfg, self.meta = load_model(checkpoint, self.device)
        self.tokenizer = Tokenizer(self.meta["tokenizer"])
        self.speakers: list[str] = list(self.meta["speakers"])
        self.styles: list[str] = list(self.meta["styles"])
        self.vocoder = None
        if vocoder and vocoder != "none":
            from .vocoder import Vocoder
            self.vocoder = Vocoder(vocoder, vocoder_generator, device=self.device)
        self.sample_rate = self.meta["mel"]["sample_rate"]
        self.hop = self.meta["mel"]["hop_length"]
        self.break_names = break_names(len(self.cfg.model.break_ms) + 1) if self.cfg.model.phrasing else ()
        defaults = {**sampling_defaults(self.cfg.model.cfm_cond_drop), **tuned_sampling(self.meta)}
        self.temperature, self.guidance, self.sway = defaults["temperature"], defaults["guidance"], defaults["sway"]
        # Recording-quality class asked of the decoder (models trained with model.quality_bins): the one
        # calibrate --tune chose, else 0 ("unknown", the average recording).
        self.quality = int(defaults.get("quality", 0)) if self.model.quality is not None else 0
        # Timing calibration (meiteilon.calibrate), applied unless use_calibration is False.
        self.calibration = synthesis_calibration(self.meta, self.device)
        self.use_calibration = True

    # -- choices -----------------------------------------------------------------
    @property
    def default_speaker(self) -> str:
        return "F" if "F" in self.speakers else self.speakers[0]

    @property
    def default_style(self) -> str:
        for want in NEUTRAL_STYLE_PREFERENCE:
            for s in self.styles:
                if s.upper() == want:
                    return s
        emotional = set(self.meta.get("emotional_styles", []))
        return next((s for s in self.styles if s not in emotional), self.styles[0])

    def _index(self, value: str | None, choices: list[str], default: str, what: str) -> int:
        value = default if value is None else value
        for i, c in enumerate(choices):
            if c.upper() == str(value).upper():
                return i
        raise ValueError(f"unknown {what} {value!r}; choose from {choices}")

    # -- core ----------------------------------------------------------------------
    @torch.no_grad()
    def synthesize_sentence(self, norm: NormalizedText, speaker: int, style: int, length_scale: float = 1.0,
                            n_steps: int = 32, temperature: float | None = None, prosody_temperature: float = 0.8,
                            tones: list[int] | None = None, solver: str = "euler", breaks: list[int] | None = None,
                            break_temperature: float = 0.0, guidance: float | None = None,
                            sway: float | None = None, quality: int | None = None) -> dict:
        """One sentence. `tones`: one per syllable (-1 = predicted); `breaks`: the
        gap class after each word (-1 = predicted); `guidance`, `sway`, `quality`:
        decoder sampling (None = this model's defaults)."""
        ts = self.tokenizer(norm)
        d = self.device
        tok = {k: torch.from_numpy(v)[None].to(d) for k, v in ts.as_dict().items() if k in TOKEN_KEYS}
        tone_override = None
        if tones is not None:
            if len(tones) != ts.n_syllables:
                raise ValueError(f"{len(tones)} tones given for {ts.n_syllables} syllables")
            tone_override = torch.tensor([tones], device=d)
        break_override = None
        if breaks is not None and any(c >= 0 for c in breaks):
            if not self.break_names:
                raise ValueError("this model was trained without phrasing (model.phrasing=false): breaks can't be set")
            pos = word_boundary_tokens(ts.sym, ts.role, ts.word_idx)
            if len(breaks) != len(pos):
                raise ValueError(f"{len(breaks)} breaks given for {len(pos)} words")
            ov = np.full(len(ts), -1, dtype=np.int64)
            for p, c in zip(pos, breaks):
                if p >= 0 and c >= 0:
                    ov[p] = c
            break_override = torch.from_numpy(ov)[None].to(d)
        out = self.model.synthesize(
            tok, torch.tensor([len(ts)], device=d), torch.tensor([speaker], device=d), torch.tensor([style], device=d),
            n_syllables=torch.tensor([ts.n_syllables], device=d), length_scale=length_scale, n_steps=n_steps,
            temperature=self.temperature if temperature is None else temperature,
            prosody_temperature=prosody_temperature, tone_override=tone_override,
            solver=solver, break_override=break_override, break_temperature=break_temperature,
            guidance=self.guidance if guidance is None else guidance, sway=self.sway if sway is None else sway,
            quality=self.quality if quality is None else int(quality),
            **(self.calibration if self.use_calibration else {}))
        out["log_mel"] = denormalize_mel(out["mel"][0].float(), self.meta)
        out["tokens"] = ts
        return out

    def __call__(self, text: str, speaker: str | None = None, style: str | None = None, length_scale: float = 1.0,
                 n_steps: int = 32, temperature: float | None = None, prosody_temperature: float = 0.8,
                 seed: int | None = 1234, tones: list[int] | None = None, solver: str = "euler",
                 breaks=None, break_temperature: float = 0.0, guidance: float | None = None,
                 sway: float | None = None, quality: int | None = None, return_details: bool = False):
        """Text -> (waveform float32 [-1, 1], sample rate). Without a vocoder the
        waveform is None and the log-mel is in the details.

        tones: one pseudo-tone per syllable of the whole text (-1 = predicted).
        breaks: the gap after chosen words, {word number: class} or one class per
        word, as an index or a name ("none", "short", "long"); see --explain.
        guidance: classifier-free guidance of the mel decoder (models trained with
        model.cfm_cond_drop > 0); sway: flow-time warp of the decoder's steps;
        quality: the recording-quality class (models trained with model.quality_bins,
        0 = unknown). None keeps this model's defaults (`self.guidance`, `self.sway`,
        `self.quality`)."""
        spk = self._index(speaker, self.speakers, self.default_speaker, "speaker")
        sty = self._index(style, self.styles, self.default_style, "style")
        norm = normalize_text(text)
        if norm.unknown:
            print(f"[tts] skipped characters that are not Meitei Mayek: {dict(norm.unknown)}")
        sentences = split_sentences(norm)
        if not sentences:
            raise ValueError("no Meitei Mayek words found in the input")
        word_breaks = parse_breaks(breaks, sum(len(s.words) for s, _ in sentences), self.break_names)
        if seed is not None:
            torch.manual_seed(seed)
        offset = w_offset = 0
        wavs, mels, details = [], [], []
        for sent, pause in sentences:
            sent_tones = sent_breaks = None
            if tones is not None:
                n = self.tokenizer(sent).n_syllables
                sent_tones, offset = tones[offset: offset + n], offset + n
            if word_breaks is not None:
                n = len(sent.words)
                sent_breaks, w_offset = word_breaks[w_offset: w_offset + n], w_offset + n
            out = self.synthesize_sentence(sent, spk, sty, length_scale, n_steps, temperature, prosody_temperature,
                                           sent_tones, solver, sent_breaks, break_temperature, guidance, sway,
                                           quality)
            mels.append(out["log_mel"].cpu())
            details.append(out)
            if self.vocoder is not None:
                wav = self.vocoder(out["log_mel"][None])[0].cpu().numpy()
                wavs.append(wav)
                wavs.append(np.zeros(int(pause * self.sample_rate), dtype=np.float32))
        wav = np.concatenate(wavs[:-1]).astype(np.float32) if wavs else None
        if return_details:
            return wav, self.sample_rate, {"mels": mels, "sentences": details}
        return wav, self.sample_rate

    # -- inspection ----------------------------------------------------------------
    def explain(self, text: str, speaker: str | None = None, style: str | None = None, seed: int = 1234,
                breaks=None, break_temperature: float = 0.0) -> str:
        """Per-syllable table: parse, predicted pseudo-tone, syllable duration and,
        after the last syllable of each word, the predicted gap (class and length)."""
        spk = self._index(speaker, self.speakers, self.default_speaker, "speaker")
        sty = self._index(style, self.styles, self.default_style, "style")
        torch.manual_seed(seed)
        ms_per_frame = 1000.0 * self.hop / self.sample_rate
        sentences = split_sentences(normalize_text(text))
        word_breaks = parse_breaks(breaks, sum(len(s.words) for s, _ in sentences), self.break_names)
        lines = []
        w_offset = 0
        for sent, _ in sentences:
            n_words = len(sent.words)
            sent_breaks = None if word_breaks is None else word_breaks[w_offset: w_offset + n_words]
            out = self.synthesize_sentence(sent, spk, sty, n_steps=4, breaks=sent_breaks,
                                           break_temperature=break_temperature)
            ts = out["tokens"]
            dur = out["durations"][0].cpu().numpy()
            brk = out.get("breaks")
            brk = None if brk is None else brk[0].cpu().numpy()
            gap_token = word_boundary_tokens(ts.sym, ts.role, ts.word_idx)
            lines.append(f"# {sent.to_string()}")
            lines.append("word\tsyllable\trhyme\tlum\ttone\tsyllable_ms\tgap_after")
            tones = out.get("tones")
            for k, s in enumerate(ts.syllables):
                tok_k = np.flatnonzero(ts.syl_idx == k)
                ms = float(dur[tok_k].sum()) * ms_per_frame
                tone = "-" if tones is None else str(int(tones[0, k]))
                if tones is not None and int(tones[0, k]) < len(self.meta.get("tone_names", [])):
                    tone = self.meta["tone_names"][int(tones[0, k])]
                w = int(ts.word_idx[tok_k[0]]) if len(tok_k) else -1
                gap = ""
                if w >= 0 and int(tok_k[-1]) == int(np.flatnonzero(ts.word_idx == w)[-1]) and gap_token[w] >= 0:
                    p = gap_token[w]
                    name = self.break_names[int(brk[p])] if brk is not None else "-"
                    gap = f"{name} {float(dur[p]) * ms_per_frame:.0f}ms"
                lines.append(f"{w + w_offset}\t{s.surface}\t{'+'.join(s.rhyme)}\t{int(s.tone_mark)}\t{tone}\t"
                             f"{ms:.0f}\t{gap}")
            w_offset += n_words
            tokens = " ".join(f"{self.tokenizer.symbols[int(a)]}/{ROLES[int(r)]}" for a, r in zip(ts.sym, ts.role))
            lines.append(f"tokens: {tokens}")
        return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", default=None)
    ap.add_argument("--text_file", default=None, help="one utterance per line")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--out_dir", default=None, help="with --text_file: one wav per line")
    ap.add_argument("--speaker", default=None)
    ap.add_argument("--style", default=None)
    ap.add_argument("--length_scale", type=float, default=1.0, help=">1 slower, <1 faster")
    ap.add_argument("--steps", type=int, default=32, help="flow-matching ODE steps")
    ap.add_argument("--temperature", type=float, default=None,
                    help=f"noise scale of the mel decoder (default: the checkpoint's tuned value, else {DEFAULT_TEMPERATURE})")
    ap.add_argument("--prosody_temperature", type=float, default=0.8)
    ap.add_argument("--solver", choices=["euler", "midpoint"], default="euler")
    ap.add_argument("--guidance", type=float, default=None,
                    help=f"classifier-free guidance of the mel decoder (default: the checkpoint's tuned value, else "
                         f"{DEFAULT_GUIDANCE} for models trained with model.cfm_cond_drop > 0, else 0)")
    ap.add_argument("--sway", type=float, default=None,
                    help=f"flow-time warp of the decoder's steps, -1..0 (default {DEFAULT_SWAY})")
    ap.add_argument("--quality", type=int, default=None,
                    help="recording-quality class for models trained with model.quality_bins (0 = unknown; "
                         "default: the checkpoint's tuned class)")
    ap.add_argument("--breaks", default=None,
                    help="force the gap after chosen words, e.g. '1:long,4:none' (word numbers from --explain)")
    ap.add_argument("--break_temperature", type=float, default=0.0,
                    help=">0 samples the gaps between words instead of taking the most likely ones")
    ap.add_argument("--no_calibration", action="store_true",
                    help="ignore the checkpoint's timing calibration (meiteilon.calibrate)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--vocoder", default="nvidia/bigvgan_v2_24khz_100band_256x", help="HF repo, folder or 'none'")
    ap.add_argument("--vocoder_generator", default=None, help="fine-tuned BigVGAN generator (g_XXXXXXXX)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--list", action="store_true", help="print speakers and styles")
    ap.add_argument("--explain", action="store_true", help="print the parse and predictions instead of audio")
    args = ap.parse_args()

    if args.list or args.explain:
        tts = MeiteiLonTTS(args.ckpt, vocoder=None, device=args.device)
        if args.list:
            print("speakers:", tts.speakers, "(default", tts.default_speaker + ")")
            print("styles:", tts.styles, "(default", tts.default_style + ")")
        if args.explain:
            print(tts.explain(args.text or "", args.speaker, args.style, args.seed, args.breaks,
                              args.break_temperature))
        return

    import soundfile as sf
    tts = MeiteiLonTTS(args.ckpt, args.vocoder, args.vocoder_generator, args.device)
    tts.use_calibration = not args.no_calibration
    if not tts.calibration:
        print("[tts] this checkpoint has no timing calibration; python -m meiteilon.calibrate --ckpt ... "
              "--data_dir ... adds one (slower, more natural timing)")
    kw = dict(speaker=args.speaker, style=args.style, length_scale=args.length_scale, n_steps=args.steps,
              temperature=args.temperature, prosody_temperature=args.prosody_temperature, seed=args.seed,
              solver=args.solver, breaks=args.breaks, break_temperature=args.break_temperature,
              guidance=args.guidance, sway=args.sway, quality=args.quality)
    if args.text_file:
        out_dir = Path(args.out_dir or "tts_out")
        out_dir.mkdir(parents=True, exist_ok=True)
        lines = [ln.strip() for ln in Path(args.text_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for i, line in enumerate(lines):
            wav, sr = tts(line, **kw)
            sf.write(out_dir / f"{i:04d}.wav", wav, sr)
            print(f"{out_dir / f'{i:04d}.wav'}  {len(wav) / sr:.2f}s  {line[:60]}")
    else:
        if not args.text:
            ap.error("give --text or --text_file")
        wav, sr = tts(args.text, **kw)
        if wav is None:
            ap.error("no vocoder: use --vocoder")
        sf.write(args.out, wav, sr)
        print(f"{args.out}  {len(wav) / sr:.2f}s")


if __name__ == "__main__":
    main()
