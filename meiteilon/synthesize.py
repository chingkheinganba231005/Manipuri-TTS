"""Text-to-speech inference for Meitei Mayek text.

    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text "ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫" --out hello.wav
    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text_file lines.txt --out_dir wavs/ --speaker M
    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --list        # speakers and styles
    python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text "..." --explain   # syllables, tones, durations

From Python:
    from meiteilon.synthesize import MeiteiLonTTS
    tts = MeiteiLonTTS("runs/E_full/best.pt")
    wav, sr = tts("ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫", speaker="F", style="NEWS")

Long input is split into sentences at sentence-final punctuation (and very long
sentences at commas); each part is synthesized separately and joined with a
short pause.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .data.dataset import TOKEN_KEYS
from .frontend.normalize import Chunk, NormalizedText, normalize_text
from .frontend.tokenizer import ROLES, Tokenizer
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
                            n_steps: int = 32, temperature: float = 0.667, prosody_temperature: float = 0.8,
                            tones: list[int] | None = None, solver: str = "euler") -> dict:
        ts = self.tokenizer(norm)
        d = self.device
        tok = {k: torch.from_numpy(v)[None].to(d) for k, v in ts.as_dict().items() if k in TOKEN_KEYS}
        tone_override = None
        if tones is not None:
            if len(tones) != ts.n_syllables:
                raise ValueError(f"{len(tones)} tones given for {ts.n_syllables} syllables")
            tone_override = torch.tensor([tones], device=d)
        out = self.model.synthesize(
            tok, torch.tensor([len(ts)], device=d), torch.tensor([speaker], device=d), torch.tensor([style], device=d),
            n_syllables=torch.tensor([ts.n_syllables], device=d), length_scale=length_scale, n_steps=n_steps,
            temperature=temperature, prosody_temperature=prosody_temperature, tone_override=tone_override,
            solver=solver)
        out["log_mel"] = denormalize_mel(out["mel"][0].float(), self.meta)
        out["tokens"] = ts
        return out

    def __call__(self, text: str, speaker: str | None = None, style: str | None = None, length_scale: float = 1.0,
                 n_steps: int = 32, temperature: float = 0.667, prosody_temperature: float = 0.8,
                 seed: int | None = 1234, tones: list[int] | None = None, solver: str = "euler",
                 return_details: bool = False):
        """Text -> (waveform float32 [-1, 1], sample rate). Without a vocoder the
        waveform is None and the log-mel is in the details."""
        spk = self._index(speaker, self.speakers, self.default_speaker, "speaker")
        sty = self._index(style, self.styles, self.default_style, "style")
        norm = normalize_text(text)
        if norm.unknown:
            print(f"[tts] skipped characters that are not Meitei Mayek: {dict(norm.unknown)}")
        sentences = split_sentences(norm)
        if not sentences:
            raise ValueError("no Meitei Mayek words found in the input")
        if seed is not None:
            torch.manual_seed(seed)
        offset = 0
        wavs, mels, details = [], [], []
        for sent, pause in sentences:
            sent_tones = None
            if tones is not None:
                n = self.tokenizer(sent).n_syllables
                sent_tones, offset = tones[offset: offset + n], offset + n
            out = self.synthesize_sentence(sent, spk, sty, length_scale, n_steps, temperature, prosody_temperature,
                                           sent_tones, solver)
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
    def explain(self, text: str, speaker: str | None = None, style: str | None = None, seed: int = 1234) -> str:
        """Per-syllable table: parse, predicted pseudo-tone and rhyme duration."""
        spk = self._index(speaker, self.speakers, self.default_speaker, "speaker")
        sty = self._index(style, self.styles, self.default_style, "style")
        torch.manual_seed(seed)
        ms_per_frame = 1000.0 * self.hop / self.sample_rate
        lines = []
        for sent, _ in split_sentences(normalize_text(text)):
            out = self.synthesize_sentence(sent, spk, sty, n_steps=4)
            ts = out["tokens"]
            dur = out["durations"][0].cpu().numpy()
            lines.append(f"# {sent.to_string()}")
            lines.append("syllable\trhyme\tlum\tphrase_final\ttone\tsyllable_ms")
            tones = out.get("tones")
            for k, s in enumerate(ts.syllables):
                ms = float(dur[ts.syl_idx == k].sum()) * ms_per_frame
                tone = "-" if tones is None else str(int(tones[0, k]))
                lines.append(f"{s.surface}\t{'+'.join(s.rhyme)}\t{int(s.tone_mark)}\t{int(s.phrase_final)}\t"
                             f"{tone}\t{ms:.0f}")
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
    ap.add_argument("--temperature", type=float, default=0.667)
    ap.add_argument("--prosody_temperature", type=float, default=0.8)
    ap.add_argument("--solver", choices=["euler", "midpoint"], default="euler")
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
            print(tts.explain(args.text or "", args.speaker, args.style, args.seed))
        return

    import soundfile as sf
    tts = MeiteiLonTTS(args.ckpt, args.vocoder, args.vocoder_generator, args.device)
    kw = dict(speaker=args.speaker, style=args.style, length_scale=args.length_scale, n_steps=args.steps,
              temperature=args.temperature, prosody_temperature=args.prosody_temperature, seed=args.seed,
              solver=args.solver)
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
