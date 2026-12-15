"""AI4Bharat Indic-TTS Manipuri (FastPitch + HiFi-GAN, MIT; Coqui TTS) on the benchmark sentences.
It reads Bengali-script Manipuri: the items' text_beng (scripts/beng2mtei.py to-beng).
Checkpoint: mni.zip of github.com/AI4Bharat/Indic-TTS, release v1-checkpoints-release. Needs
`pip install coqui-tts six` with torch and torchaudio; its memory grows with each sentence,
so the optional last argument caps the sentences per run (the run resumes).

    python benchmark/baselines/indictts_fastpitch.py mni benchmark/rasa40.json bench/fastpitch [MAX]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from TTS.utils.synthesizer import Synthesizer

torch.set_num_threads(1)
md, items, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((md / "fastpitch/config.json").read_text())
cfg["speakers_file"] = str(md / "fastpitch/speakers.pth")
cfg.setdefault("model_args", {})["speakers_file"] = str(md / "fastpitch/speakers.pth")
fixed = out / "_fastpitch_config.json"
fixed.write_text(json.dumps(cfg))
syn = Synthesizer(tts_checkpoint=str(md / "fastpitch/best_model.pth"), tts_config_path=str(fixed),
                  tts_speakers_file=str(md / "fastpitch/speakers.pth"),
                  vocoder_checkpoint=str(md / "hifigan/best_model.pth"),
                  vocoder_config=str(md / "hifigan/config.json"), use_cuda=False)
sr = syn.output_sample_rate
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
done_now = 0
for it in items:
    if done_now >= max_new:
        break
    path = out / f"{it['id']}.wav"
    if path.exists():
        continue
    t0 = time.time()
    wav = syn.tts(it["text_beng"], speaker_name="female" if it["speaker"] == "F" else "male")
    sf.write(path, np.asarray(wav, np.float32), sr)
    print(f"{it['id']} {len(wav) / sr:.2f}s in {time.time() - t0:.1f}s", flush=True)
    done_now += 1
