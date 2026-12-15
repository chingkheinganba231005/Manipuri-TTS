"""Compare TTS systems on the same Manipuri sentences.

The benchmark set (`benchmark/rasa40.json`) is 40 sentences of Rasa's test
split, 20 per speaker, across reading, conversation, names, commands and
emotional styles; each item carries the Meitei Mayek text, a Bengali-script
rendering for systems that read Bengali script (`scripts/beng2mtei.py to-beng`),
the speaker and style, and the path of the recording. A system is a folder of
`<id>.wav`. Every system, and the recordings themselves, is scored the same way:

* intelligibility: CER and WER of AI4Bharat's Manipuri IndicConformer
  (`meiteilon.asr`) against the Meitei Mayek text, pooled;
* naturalness: UTMOS; audio quality: DNSMOS P.835 (`meiteilon.mos`);
* speaking time against the recording.

    python -m meiteilon.benchmark synth --ckpt runs/final/best_asr.pt --out bench/meiteilon
    python -m meiteilon.benchmark score --data_dir data/rasa_mni --out bench/results.json \\
        --recordings meiteilon=bench/meiteilon parler=bench/parler
    python -m meiteilon.benchmark table bench/results.json

`benchmark/results.json` holds the scores of the other Manipuri systems,
computed once (`benchmark/README.md` says how); `score --merge` adds them to a
table, so a new checkpoint is compared without running those systems again.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ITEMS = REPO / "benchmark" / "rasa40.json"


def load_items(path: str | Path = DEFAULT_ITEMS) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize(rows: list[dict]) -> dict:
    """Pooled error rates, mean quality scores and total speaking time against the recordings."""
    if not rows:
        return {"n": 0}
    ce, ch = sum(r["char_errors"] for r in rows), sum(r["chars"] for r in rows)
    we, wn = sum(r["word_errors"] for r in rows), sum(r["words"] for r in rows)
    mean = lambda k: float(np.nanmean([r[k] for r in rows]))  # noqa: E731
    return {"n": len(rows), "cer": ce / max(1, ch), "wer": we / max(1, wn), "utmos": mean("utmos"),
            "dnsmos_ovrl": mean("ovrl"), "dnsmos_sig": mean("sig"), "dnsmos_bak": mean("bak"),
            "dur_ratio": sum(r["dur"] for r in rows) / max(1e-9, sum(r["dur_ref"] for r in rows))}


def score_system(name: str, wav_dir: Path | None, items: list[dict], data_dir: Path, asr, utmos, dnsmos) -> dict:
    import soundfile as sf

    from .asr import error_counts
    from .mos import to16k
    rows = []
    for it in items:
        ref_path = data_dir / it["wav"]
        path = ref_path if wav_dir is None else wav_dir / f"{it['id']}.wav"
        if not path.exists():
            continue
        wav, sr = sf.read(path, dtype="float32")
        x = to16k(wav, sr)
        ref_info = sf.info(ref_path) if ref_path.exists() else None
        hyp = asr.transcribe(x, 16000)
        rows.append({"id": it["id"], "speaker": it["speaker"], "style": it.get("style"), "hyp": hyp,
                     **error_counts(it["text"], hyp), "utmos": utmos(x), **dnsmos(x), "dur": len(x) / 16000,
                     "dur_ref": ref_info.duration if ref_info else float("nan")})
    return {"summary": summarize(rows), "rows": rows}


COLUMNS = [("cer", "CER ↓", "{:.3f}"), ("wer", "WER ↓", "{:.3f}"), ("utmos", "UTMOS ↑", "{:.2f}"),
           ("dnsmos_ovrl", "DNSMOS ↑", "{:.2f}"), ("dur_ratio", "time / recording", "{:.2f}")]


def table(results: dict, labels: dict | None = None) -> str:
    labels = labels or {}
    lines = ["| system | n | " + " | ".join(c[1] for c in COLUMNS) + " |",
             "|---|---|" + "---|" * len(COLUMNS)]
    for name, res in results.items():
        s = res["summary"]
        cells = [fmt.format(s[k]) if k in s else "" for k, _, fmt in COLUMNS]
        lines.append(f"| {labels.get(name, name)} | {s.get('n', 0)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth", help="render the benchmark sentences with a MeiteiLon checkpoint")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--items", default=str(DEFAULT_ITEMS))
    s.add_argument("--out", required=True)
    s.add_argument("--steps", type=int, default=32)
    s.add_argument("--temperature", type=float, default=None)
    s.add_argument("--guidance", type=float, default=None)
    s.add_argument("--seed", type=int, default=1234)
    s.add_argument("--device", default="cpu")
    c = sub.add_parser("score", help="score folders of <id>.wav")
    c.add_argument("systems", nargs="*", help="name=folder")
    c.add_argument("--items", default=str(DEFAULT_ITEMS))
    c.add_argument("--data_dir", required=True, help="prepared Rasa data (for the recordings and their durations)")
    c.add_argument("--recordings", action="store_true", help="also score the recordings themselves")
    c.add_argument("--out", required=True)
    c.add_argument("--merge", default=None, help="a results.json whose systems are added to the table")
    c.add_argument("--asr", default=None, help="ASR repository or local folder (default: meiteilon.asr's)")
    t = sub.add_parser("table", help="markdown table of a results.json")
    t.add_argument("results")
    args = ap.parse_args()

    if args.cmd == "synth":
        import soundfile as sf

        from .synthesize import MeiteiLonTTS
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        tts = MeiteiLonTTS(args.ckpt, device=args.device)
        kw = {"n_steps": args.steps, "seed": args.seed}
        if args.temperature is not None:
            kw["temperature"] = args.temperature
        if args.guidance is not None:
            kw["guidance"] = args.guidance
        for it in load_items(args.items):
            path = out / f"{it['id']}.wav"
            if path.exists():
                continue
            t0 = time.time()
            style = it.get("style") if it.get("style") in tts.styles else None
            wav, sr = tts(it["text"], speaker=it["speaker"], style=style, **kw)
            sf.write(path, wav, sr)
            print(f"{it['id']} {len(wav) / sr:.2f}s in {time.time() - t0:.1f}s", flush=True)
        return

    if args.cmd == "table":
        print(table(json.loads(Path(args.results).read_text(encoding="utf-8"))))
        return

    from .asr import ASR_REPO, ManipuriASR
    from .mos import DNSMOS, UTMOS
    items, data_dir, out = load_items(args.items), Path(args.data_dir), Path(args.out)
    asr, utmos, dnsmos = ManipuriASR(args.asr or ASR_REPO, threads=1), UTMOS(), DNSMOS()
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    systems = ([("recordings", None)] if args.recordings else []) + \
        [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in args.systems]
    for name, folder in systems:
        results[name] = score_system(name, folder, items, data_dir, asr, utmos, dnsmos)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in results[name]["summary"].items()},
              flush=True)
    if args.merge:
        for name, res in json.loads(Path(args.merge).read_text(encoding="utf-8")).items():
            results.setdefault(name, res)
    print(table(results))


if __name__ == "__main__":
    main()
