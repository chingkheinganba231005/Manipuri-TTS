"""A tiny stand-in for ai4bharat/Rasa (Manipuri) with the same parquet layout.

Audio is synthetic but speech-like: every syllable from the frontend's parse is
rendered as a consonant burst plus a formant-filtered glottal source, and each
syllable of each word carries a fixed hidden "tone" (level or falling) so tone
discovery has a lexical pattern to find. Some words are followed by a short or
a long pause (fixed per word) so that phrasing has gaps to learn. Used by the
pipeline test and for trying the scripts without downloading the corpus.

    python tests/fake_rasa.py --out /tmp/fake_rasa/Manipuri
"""

from __future__ import annotations

import argparse
import hashlib
import io
import random
from pathlib import Path

import numpy as np

SR = 48000
FORMANTS = {"A": (650, 1150), "AA": (800, 1300), "I": (300, 2300), "U": (320, 800), "E": (450, 2000),
            "O": (450, 850), "EI": (450, 2000), "OU": (450, 850)}
SENTENCES = [
    "ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯑꯐꯕ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫", "ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫", "ꯅꯪ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ?",
    "ꯉꯁꯤ ꯅꯨꯃꯤꯠ ꯑꯁꯤ ꯌꯥꯝꯅ ꯐꯩ꯫", "ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", "ꯃꯍꯥꯛ ꯃꯆꯥ ꯑꯃꯥ ꯂꯩ꯫",
    "ꯂꯩꯃꯥꯏ ꯑꯁꯤ ꯌꯥꯝꯅ ꯁꯥꯡꯏ꯫", "ꯃꯈꯣꯏ ꯁꯀꯣꯜ ꯆꯠꯂꯝꯃꯤ, ꯑꯗꯨꯕꯨ ꯍꯟꯂꯛꯂꯦ꯫", "ꯏꯁꯤꯡ ꯇꯨꯡꯂꯤ꯫",
    "ꯃꯇꯝ ꯱꯲ ꯇꯥꯔꯦ꯫", "ꯑꯃꯨꯛ ꯍꯟꯅ ꯍꯥꯌꯕꯤꯌꯨ!", "ꯅꯍꯥꯛꯀꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?", "ꯃꯔꯨꯞ ꯑꯅꯤ ꯂꯥꯛꯀꯅꯤ꯫",
    "ꯄꯨꯊꯧ ꯑꯁꯤ ꯌꯥꯝꯅ ꯃꯔꯨ ꯑꯣꯏ꯫", "ꯇꯨꯃꯤꯟꯅ ꯂꯩꯌꯨ꯫", "ꯀꯥꯡꯂꯩꯄꯥꯛ ꯑꯁꯤ ꯑꯩꯈꯣꯌꯒꯤ ꯂꯝꯅꯤ꯫",
]
STYLES = ["NEWS", "BOOK", "ANGER"]


def _tone(word: str, k: int) -> int:
    return int(hashlib.md5(f"{word}/{k}".encode()).hexdigest(), 16) % 2


def _gap(word: str) -> float:
    """Pause after a word inside a sentence: none for half the words, else short or long."""
    return (0.0, 0.0, 0.18, 0.4)[int(hashlib.md5(f"{word}/gap".encode()).hexdigest(), 16) % 4]


def _formant_filter(x: np.ndarray, freqs: tuple, sr: int) -> np.ndarray:
    import scipy.signal as ss
    y = np.zeros_like(x)
    for f, g in zip(freqs, (1.0, 0.6)):
        b, a = ss.iirpeak(f, f / 120.0, fs=sr)
        y += g * ss.lfilter(b, a, x)
    return y


def render(text: str, speaker: str, style: str, rng: random.Random) -> np.ndarray:
    from meiteilon.frontend.tokenizer import Tokenizer
    ts = Tokenizer("parser")(text)
    base = 210.0 if speaker == "F" else 115.0
    if style == "ANGER":
        base *= 1.25
    out = [np.zeros(int(0.15 * SR))]
    word_of = {}
    for s in ts.syllables:
        word_of.setdefault(s.word_index, ts.words[s.word_index])
    n = max(1, len(ts.syllables))
    for i, s in enumerate(ts.syllables):
        decl = 1.0 - 0.15 * i / n                       # phrase declination
        tone = _tone(word_of[s.word_index], s.index_in_word)
        dur = rng.uniform(0.11, 0.17) + 0.05 * len(s.rhyme)
        nv = int(dur * SR)
        t = np.arange(nv) / SR
        f_start = base * decl * (1.08 if tone else 1.0)
        f_end = base * decl * (0.82 if tone else 0.99)
        f0 = f_start + (f_end - f_start) * t / dur
        phase = 2 * np.pi * np.cumsum(f0) / SR
        src = 2 * ((phase / (2 * np.pi)) % 1.0) - 1
        voiced = _formant_filter(src, FORMANTS.get(s.rhyme[0], (500, 1500)), SR)
        voiced *= np.hanning(nv) ** 0.3
        if not s.surface.startswith("ꯑ"):  # consonant onset
            burst = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(int(0.04 * SR)) * 0.15
            out.append(burst)
        out.append(voiced / (np.abs(voiced).max() + 1e-9) * (0.6 if style == "ANGER" else 0.35))
        if s.phrase_final and i < n - 1:
            out.append(np.zeros(int(0.2 * SR)))
        elif s.index_in_word == s.n_in_word - 1 and i < n - 1 and _gap(word_of[s.word_index]):
            out.append(np.zeros(int(_gap(word_of[s.word_index]) * SR)))
    out.append(np.zeros(int(0.2 * SR)))
    wav = np.concatenate(out).astype(np.float32)
    return wav + np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(wav)).astype(np.float32) * 1e-3


def make_fake_rasa(out_dir: str | Path, n_train: int = 48, n_test: int = 12, seed: int = 0,
                   texts: list[str] | None = None) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    texts = texts or SENTENCES
    rng = random.Random(seed)
    counter = {}

    def rows(n: int) -> list[dict]:
        rs = []
        for _ in range(n):
            speaker = rng.choice(["F", "M"])
            style = rng.choice(STYLES)
            text = rng.choice(texts)
            key = (speaker, style)
            counter[key] = counter.get(key, 0) + 1
            name = f"MNI_{speaker}_{style}_{counter[key]:05d}"
            wav = render(text, speaker, style, rng)
            buf = io.BytesIO()
            sf.write(buf, wav, SR, format="WAV", subtype="PCM_16")
            rs.append({"filename": name, "text": text, "language": "Manipuri",
                       "gender": "Female" if speaker == "F" else "Male", "style": style,
                       "duration": f"{len(wav) / SR:.2f}", "wav_path": f"{name}.wav",
                       "audio": {"bytes": buf.getvalue(), "path": f"{name}.wav"}})
        return rs

    def write(rs: list[dict], name: str) -> None:
        pq.write_table(pa.Table.from_pylist(rs), out / name)

    half = n_train // 2
    write(rows(half), "train-00000-of-00002.parquet")
    write(rows(n_train - half), "train-00001-of-00002.parquet")
    write(rows(n_test), "test-00000-of-00001.parquet")
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=48)
    ap.add_argument("--n_test", type=int, default=12)
    ap.add_argument("--texts", default=None, help="optional text file, one sentence per line")
    a = ap.parse_args()
    texts = None
    if a.texts:
        texts = [ln.strip() for ln in Path(a.texts).read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(make_fake_rasa(a.out, a.n_train, a.n_test, texts=texts))
