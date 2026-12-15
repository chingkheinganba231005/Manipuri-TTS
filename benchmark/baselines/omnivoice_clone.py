"""OmniVoice (k2-fsa, zero-shot TTS for 600+ languages incl. Manipuri; code Apache-2.0, model CC-BY-NC-4.0)
on the benchmark sentences. Each Rasa speaker is cloned from one of their training recordings
(benchmark/omnivoice_refs.json: about 7 s each, transcribed exactly by the Manipuri recognizer), so it
speaks in the same voice as the test recordings; the language is given as "mni".
Needs `pip install omnivoice` (torch); the model is k2-fsa/OmniVoice on the Hugging Face Hub.

    hf download k2-fsa/OmniVoice --local-dir omnivoice_model
    python benchmark/baselines/omnivoice_clone.py omnivoice_model benchmark/rasa40.json \
        benchmark/omnivoice_refs.json data/rasa_mni bench/omnivoice [--script mtei|beng]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from omnivoice import OmniVoice


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("items"); ap.add_argument("refs")
    ap.add_argument("data_dir"); ap.add_argument("out")
    ap.add_argument("--script", default="mtei", choices=["mtei", "beng"],
                    help="read the Meitei Mayek text or its Bengali-script spelling (text_beng)")
    ap.add_argument("--max", type=int, default=10**9); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))[: a.max]
    refs = json.loads(Path(a.refs).read_text(encoding="utf-8"))
    model = OmniVoice.from_pretrained(a.model_dir, device_map="cpu", dtype=torch.float32)
    prompts = {}
    for it in items:
        path = out / f"{it['id']}.wav"
        if path.exists():
            continue
        spk = it["speaker"]
        if spk not in prompts:
            r = refs[spk]
            prompts[spk] = model.create_voice_clone_prompt(ref_audio=str(Path(a.data_dir) / r["wav"]),
                                                           ref_text=r["text"])
        t0 = time.time()
        text = it["text"] if a.script == "mtei" else it["text_beng"]
        wav = model.generate(text=text, language="mni", voice_clone_prompt=prompts[spk])[0]
        sf.write(path, np.asarray(wav, np.float32), 24000)
        print(f"{it['id']} {len(wav) / 24000:.2f}s in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
