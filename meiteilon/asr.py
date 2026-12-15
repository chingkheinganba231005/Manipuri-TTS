"""Intelligibility by speech recognition: character and word error rates of an
ASR transcript of the audio against the text it should say.

The recognizer is AI4Bharat's IndicConformer for Manipuri (hybrid CTC/RNNT,
large, MIT licence), in the ONNX export by OpenVoiceOS, decoded with CTC
through `onnx-asr` (`pip install -e .[asr]`). It writes Meitei Mayek and needs
no GPU. Run it on the recordings too: their error rate is the floor that any
synthesis is compared against.

    # a folder of <id>.wav (e.g. `meiteilon.evaluate --mode free --save_wavs`)
    python -m meiteilon.asr --manifest data/rasa_mni/test.jsonl --wavs eval/E_free/wavs --out eval/E_free/asr.json
    # the recordings themselves
    python -m meiteilon.asr --manifest data/rasa_mni/test.jsonl --recordings --max_utts 300 --out eval/rec_asr.json

Scoring: reference and transcript both go through the project's normalizer
(numbers spelled out, punctuation dropped), and the two spellings of the I
coda (U+ABE2 and U+ABCF) are folded together. CER counts characters without
spaces, because writers split compounds and suffixes differently; WER counts
words. Both are pooled: total edits over total reference length.
"""
from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np

from .frontend.normalize import normalize_text

ASR_REPO = "OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-mni-onnx"
ASR_RATE = 16000
_FOLD = {"ꯢ": "ꯏ"}  # LONSUM I and the letter I spell the same coda


def asr_words(text: str) -> list[str]:
    """Normalized words, for scoring only."""
    return ["".join(_FOLD.get(ch, ch) for ch in w) for w in normalize_text(text).words]


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def error_counts(reference: str, hypothesis: str) -> dict:
    """Edits and reference lengths for characters (spaces removed) and words."""
    rw, hw = asr_words(reference), asr_words(hypothesis)
    rc, hc = "".join(rw), "".join(hw)
    return {"char_errors": edit_distance(rc, hc), "chars": len(rc),
            "word_errors": edit_distance(rw, hw), "words": len(rw)}


def pooled(counts: list[dict]) -> dict:
    c = sum(x["chars"] for x in counts)
    w = sum(x["words"] for x in counts)
    return {"cer": sum(x["char_errors"] for x in counts) / max(1, c),
            "wer": sum(x["word_errors"] for x in counts) / max(1, w), "n_utts": len(counts)}


def resample(wav: np.ndarray, sr: int, target: int = ASR_RATE) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != target:
        from scipy.signal import resample_poly
        g = gcd(sr, target)
        wav = resample_poly(wav, target // g, sr // g)
    return wav.astype(np.float32)


def download_asr(repo: str = ASR_REPO) -> Path:
    """The fp32 export in a plain folder (ONNX Runtime refuses external weights
    behind the Hugging Face cache's symlinks)."""
    import os

    from huggingface_hub import snapshot_download
    root = Path(os.environ.get("MEITEILON_CACHE", Path.home() / ".cache" / "meiteilon"))
    folder = root / "asr" / repo.replace("/", "--")
    snapshot_download(repo, local_dir=folder,
                      allow_patterns=["config.json", "vocab.txt", "model.onnx", "model.onnx_data"])
    return folder


class ManipuriASR:
    """Transcribe Manipuri speech into Meitei Mayek.

    `source` is the Hugging Face repository of the ONNX export (downloaded once,
    about 0.5 GB, into ~/.cache/meiteilon or $MEITEILON_CACHE) or a local
    folder holding it. `threads` caps
    ONNX Runtime's threads; 1 suits a CPU that is also training.
    """

    def __init__(self, source: str = ASR_REPO, threads: int | None = None):
        try:
            import onnx_asr
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("speech recognition needs `pip install onnx-asr`") from e
        kw = {}
        if threads:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            kw["sess_options"] = so
        folder = Path(source) if Path(source).is_dir() else download_asr(source)
        self.model = onnx_asr.load_model("nemo-conformer-ctc", folder, **kw)
        self.source = str(source)

    def transcribe(self, wav: np.ndarray, sample_rate: int) -> str:
        out = self.model.recognize(resample(wav, sample_rate), sample_rate=ASR_RATE)
        return out if isinstance(out, str) else getattr(out, "text", str(out))


def main() -> None:
    import soundfile as sf

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="jsonl with id and text (and wav, for --recordings)")
    ap.add_argument("--wavs", default=None, help="folder of <id>.wav to score")
    ap.add_argument("--recordings", action="store_true", help="score the manifest's own recordings")
    ap.add_argument("--data_dir", default=None, help="root of the manifest's wav paths (default: its folder)")
    ap.add_argument("--max_utts", type=int, default=0)
    ap.add_argument("--asr", default=ASR_REPO, help="ONNX export: Hugging Face repository or local folder")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None, help="json with the pooled scores and every transcript")
    args = ap.parse_args()
    if bool(args.wavs) == args.recordings:
        ap.error("give exactly one of --wavs and --recordings")

    rows = [json.loads(ln) for ln in open(args.manifest, encoding="utf-8") if ln.strip()]
    root = Path(args.data_dir or Path(args.manifest).parent)
    if args.wavs:
        rows = [r for r in rows if (Path(args.wavs) / f"{r['id']}.wav").exists()]
    if args.max_utts:
        rows = rows[: args.max_utts]
    if not rows:
        ap.error("no utterances to score")
    asr = ManipuriASR(args.asr, args.threads)
    items = []
    for n, r in enumerate(rows, 1):
        path = Path(args.wavs) / f"{r['id']}.wav" if args.wavs else root / r["wav"]
        wav, sr = sf.read(path, dtype="float32")
        hyp = asr.transcribe(wav, sr)
        items.append({"id": r["id"], "text": r["text"], "asr": hyp, **error_counts(r["text"], hyp)})
        print(f"\r{n}/{len(rows)}", end="", flush=True)
    print()
    res = {**pooled(items), "asr": asr.source, "items": items}
    print(f"CER {res['cer']:.4f}  WER {res['wer']:.4f}  ({res['n_utts']} utterances)")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
