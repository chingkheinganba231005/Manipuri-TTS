"""Build and publish the in-browser MeiteiLon demo: a free static Hugging Face Space.

    HF_WRITE_TOKEN=... python scripts/build_web_space.py --model runs/polish/meiteilon_polished.pt \\
        --space Chingkheinganba/meiteilon-tts --model_repo Chingkheinganba/meiteilon-tts-web

The voice runs in each visitor's browser (ONNX Runtime Web: WebGPU when the device has it, else
WebAssembly), so the Space needs no server, has no queue and no usage limit, and static Spaces are
free for everyone. Steps:

  1. Export the model to ONNX (meiteilon.web_export) and check the export against PyTorch on a few
     sentences, from the same noise.
  2. Record the example clips with the PyTorch model (the page plays them at once).
  3. Put the page together: web/ plus site.json (where the model is) and the Space's README.
  4. Upload the ONNX files to a public model repo, then the page to the Space (created if missing),
     and check that both answer as a browser will ask them.

--dry_run stops before the upload and puts the model next to the page (site/model/), so the folder
can be served and tried locally (python -m http.server inside it).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAGE_FILES = ["index.html", "ui.css", "ui.js", "frontend.js", "engine.js", "worker.js", "icon.svg", "mayek.ttf",
              "OFL.txt", "examples.json"]
UI_STYLES = {"NEWS", "BOOK", "CONV", "HAPPY", "SAD", "SURPRISE"}
CHECK_TEXTS = ["ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯑꯐꯕ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫", "ꯀꯔꯤ, ꯅꯍꯥꯛ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ? ꯲꯰꯲꯴ ꯗ ꯑꯩ ꯂꯥꯛꯀꯅꯤ!"]


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(np.clip(np.round(samples * 32768), -32768, 32767).astype("<i2").tobytes())


def check_model(model: Path) -> None:
    from meiteilon.utils import load_model
    _, _, meta = load_model(model, "cpu")
    if set(meta["speakers"]) != {"F", "M"} or not UI_STYLES <= set(meta["styles"]):
        raise SystemExit(f"{model}: the page offers voices F/M and styles {sorted(UI_STYLES)}; this model has "
                         f"{meta['speakers']} and {meta['styles']}")
    if not meta.get("calibration"):
        raise SystemExit(f"{model}: not calibrated (run python -m meiteilon.calibrate first)")


def export(model: Path, out: Path, vocoder: str | None, generator: str | None) -> dict:
    from meiteilon.web_export import check_parity, export_all
    meta = export_all(model, out, vocoder, generator)
    total = sum(v["bytes"] for v in meta["files"].values())
    sizes = ", ".join("%s %.1f MB" % (k, v["bytes"] / 1e6) for k, v in meta["files"].items())
    print(f"exported {sizes}; total {total / 1e6:.0f} MB")
    for row in check_parity(model, out, CHECK_TEXTS, vocoder_source=vocoder, vocoder_generator=generator):
        print(f"  check: {row['text'][:40]}… durations {'same' if row['durations_equal'] else 'DIFFER'}, "
              f"tones {'same' if row['tones_equal'] else 'DIFFER'}, mel max diff {row['mel_max_diff']:.4f}, "
              f"waveform SNR {row.get('wav_snr_db', float('nan')):.1f} dB")
        if not (row["durations_equal"] and row["tones_equal"] and row["breaks_equal"]):
            raise SystemExit("the export does not match PyTorch (timing, tones or breaks)")
        if row["mel_max_diff"] > 0.05 or row.get("wav_snr_db", 99) < 15:   # a broken export is far worse
            raise SystemExit("the export does not match PyTorch closely enough")
    return meta


def record_examples(model: Path, site: Path, vocoder: str | None, generator: str | None, device: str | None) -> None:
    """The page plays these files for its examples (style NEWS): say them as the model does in Python."""
    from meiteilon.synthesize import MeiteiLonTTS
    tts = MeiteiLonTTS(model, vocoder=vocoder or "nvidia/bigvgan_v2_24khz_100band_256x", vocoder_generator=generator,
                       device=device)
    examples = json.loads((site / "examples.json").read_text(encoding="utf-8"))
    samples = site / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(examples):
        for voice in ("F", "M"):
            wav, rate = tts(text, speaker=voice, style="NEWS", n_steps=32)
            write_wav(samples / f"{i}-{voice}.wav", wav, rate)
    print(f"recorded {2 * len(examples)} example clips")


def git_commit() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


SPACE_README = """---
title: MeiteiLon
emoji: 🎙️
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
short_description: Manipuri text to speech that runs in your browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
models:
  - {model_repo}
---

# MeiteiLon

Type a sentence in Meitei Mayek (or pick an example), choose a voice and a speaking style, and listen to
synthetic Manipuri speech.

The voice runs **in your browser**, on your own device: your text is never sent anywhere. The first time,
the browser downloads the voice once (about {mb} MB) and keeps it for next time. With a GPU (WebGPU, in
current Chrome, Edge and Safari) a sentence takes a few seconds; without one it runs on the CPU, slower and
with 16 instead of 32 refinement steps. The example clips are recorded in advance by the same model.

The voices are synthetic. Pronunciation and tone can be wrong.

## Model and attribution

- [MeiteiLon TTS]({code}) by chingkheinganba231005: {note}. The model files are in
  [{model_repo}](https://huggingface.co/{model_repo}). The embedded MeiteiLon-BERT uses additional text from
  Manipuri Wikipedia (CC BY-SA).
- Training recordings from [AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa), *Rasa: Towards
  Building an Expressive Multilingual Text-To-Speech Dataset for Indian Languages*, licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Audio here is model-generated.
- [NVIDIA BigVGAN v2](https://huggingface.co/nvidia/bigvgan_v2_24khz_100band_256x), 24 kHz, MIT.
- [ONNX Runtime Web](https://onnxruntime.ai), MIT. Noto Sans Meetei Mayek, SIL Open Font License 1.1 (OFL.txt).
"""

MODEL_README = """---
library_name: onnxruntime
pipeline_tag: text-to-speech
language:
  - mni
tags:
  - meitei-mayek
  - manipuri
  - onnx
---

# MeiteiLon TTS for the browser (ONNX)

[MeiteiLon TTS]({code}) exported for [ONNX Runtime Web](https://onnxruntime.ai): the model behind the
[MeiteiLon Space](https://huggingface.co/spaces/{space}). {note}.

| file | what it does |
|---|---|
| `text.onnx` | tokens, voice, style, speed → token durations, phrase breaks, token states |
| `prosody.onnx` | syllable pitch contours (prosody flow, noise as input) → per-frame decoder condition |
| `flow.onnx` | one Euler step of the flow-matching mel decoder, with classifier-free guidance |
| `vocoder.onnx` | NVIDIA BigVGAN v2 (24 kHz, 100 bands): log mel → waveform |
| `meta.json` | voices, styles, tuned sampling settings, mel statistics, token symbols, file hashes |

Weights are stored as float16 and used as float32. The text frontend (Meitei Mayek normalizer, syllable
parser, tokenizer) and the loop between the graphs are `web/frontend.js` and `web/engine.js` in the GitHub
repository; `meiteilon/web_export.py` writes these files and checks them against PyTorch.

Attribution: trained on [AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) (CC BY 4.0);
MeiteiLon-BERT also read Manipuri Wikipedia (CC BY-SA); vocoder
[NVIDIA BigVGAN v2](https://huggingface.co/nvidia/bigvgan_v2_24khz_100band_256x) (MIT).
"""


def assemble(out: Path, model_dir: Path, model_url: str, mb: int, space: str, model_repo: str, note: str) -> Path:
    site = out / "site"
    if site.exists():
        shutil.rmtree(site)
    site.mkdir(parents=True)
    for f in PAGE_FILES:
        shutil.copy2(ROOT / "web" / f, site / f)
    (site / "site.json").write_text(json.dumps({"model": model_url, "model_mb": mb}), encoding="utf-8")
    commit = git_commit()
    code = f"https://github.com/chingkheinganba231005/Manipuri-TTS/tree/{commit}" if commit else \
        "https://github.com/chingkheinganba231005/Manipuri-TTS"
    (site / "README.md").write_text(SPACE_README.format(model_repo=model_repo, mb=mb, code=code, note=note),
                                    encoding="utf-8")
    (model_dir / "README.md").write_text(MODEL_README.format(code=code, space=space, note=note[0].upper() + note[1:]),
                                         encoding="utf-8")
    return site


def check_token(token: str | None, repos: list[str]) -> None:
    """Fail before the build, not after it, if the token cannot create or update the repos."""
    if not token:
        raise SystemExit("set HF_WRITE_TOKEN to a Hugging Face token with write access")
    from huggingface_hub import HfApi
    me = HfApi(token=token).whoami()
    role = (me.get("auth") or {}).get("accessToken", {}).get("role")
    if role == "read":
        raise SystemExit("this Hugging Face token is read-only: make one with write access")
    owners = {me["name"].lower()} | {o["name"].lower() for o in me.get("orgs", [])}
    for repo in repos:
        if repo.split("/")[0].lower() not in owners:
            raise SystemExit(f"signed in as {me['name']}, who cannot write to {repo}")
    print("signed in as", me["name"])


def upload_model(api, model_dir: Path, model_repo: str) -> str:
    """-> the commit the files were uploaded in (the page asks for that exact revision)."""
    api.create_repo(model_repo, repo_type="model", private=False, exist_ok=True)
    info = api.upload_folder(repo_id=model_repo, repo_type="model", folder_path=str(model_dir),
                             commit_message="MeiteiLon web export")
    commit = getattr(info, "oid", None) or api.model_info(model_repo).sha
    print(f"model files in https://huggingface.co/{model_repo} (revision {commit[:12]})")
    return commit


def static_url(api, space: str) -> str:
    try:
        host = getattr(api.space_info(space), "host", None)
    except Exception:
        host = None
    return (host or "https://" + re.sub(r"[^a-z0-9-]", "-", space.replace("/", "-").lower()) + ".static.hf.space").rstrip("/")


def publish_space(api, site: Path, space: str) -> None:
    if not api.repo_exists(space, repo_type="space"):
        api.create_repo(space, repo_type="space", space_sdk="static", private=False)
        print("created the static Space", space)
    api.upload_folder(repo_id=space, repo_type="space", folder_path=str(site), commit_message="MeiteiLon in the browser",
                      delete_patterns=["*.py", "requirements.txt", "voice.enc", "vocoder/*", "meiteilon/*", "static/*",
                                       "release-*.txt"])
    print(f"page uploaded: https://huggingface.co/spaces/{space}")


def check_live(api, space: str, model_url: str, wait_minutes: float) -> None:
    """Fetch what a browser will fetch: the page (with its isolation headers), site.json and the model files."""
    import requests
    origin = static_url(api, space)
    deadline = time.time() + 60 * wait_minutes
    while True:
        try:
            r = requests.get(origin + "/site.json", timeout=30)
            if r.ok and r.json().get("model") == model_url:
                break
        except (requests.RequestException, ValueError):
            pass
        if time.time() > deadline:
            raise SystemExit(f"{origin} did not serve the new page within {wait_minutes} minutes")
        time.sleep(15)
    page = requests.get(origin + "/", timeout=30)
    coep = page.headers.get("cross-origin-embedder-policy")
    print(f"page live at {origin}/ (cross-origin isolation: {'on' if coep else 'off: WASM runs single-threaded'})")
    meta = requests.get(model_url + "meta.json", headers={"Origin": origin}, timeout=30)
    meta.raise_for_status()
    if meta.headers.get("access-control-allow-origin") not in ("*", origin):
        raise SystemExit("the model repo does not allow the page to read its files (CORS)")
    for name, info in meta.json()["files"].items():
        r = requests.get(model_url + name, headers={"Origin": origin, "Range": "bytes=0-15"}, timeout=60)
        if r.status_code not in (200, 206) or r.headers.get("access-control-allow-origin") not in ("*", origin):
            raise SystemExit(f"{name}: not readable from the page ({r.status_code})")
    print("model files readable from the page")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the calibrated MeiteiLon checkpoint to publish")
    ap.add_argument("--space", default="Chingkheinganba/meiteilon-tts", help="the static Space (created if missing)")
    ap.add_argument("--model_repo", default="Chingkheinganba/meiteilon-tts-web",
                    help="public model repo for the ONNX files (created if missing)")
    ap.add_argument("--out", default="web_build")
    ap.add_argument("--vocoder", default=None, help="BigVGAN folder or HF repo (default: NVIDIA's 24 kHz model)")
    ap.add_argument("--vocoder_generator", default=None, help="a fine-tuned BigVGAN generator")
    ap.add_argument("--model_note", default="the calibrated model from the polish run (heads refitted, step 150k)")
    ap.add_argument("--device", default=None, help="for recording the examples")
    ap.add_argument("--wait_minutes", type=float, default=10)
    ap.add_argument("--dry_run", action="store_true", help="build and check, upload nothing")
    args = ap.parse_args()

    token = os.environ.get("HF_WRITE_TOKEN")
    if not args.dry_run:
        check_token(token, [args.space, args.model_repo])
    model = Path(args.model)
    check_model(model)
    out = Path(args.out)
    model_dir = out / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    meta = export(model, model_dir, args.vocoder, args.vocoder_generator)
    mb = round(sum(v["bytes"] for v in meta["files"].values()) / 1e6)
    if args.dry_run:
        site = assemble(out, model_dir, "./model/", mb, args.space, args.model_repo, args.model_note)
        record_examples(model, site, args.vocoder, args.vocoder_generator, args.device)
        shutil.copytree(model_dir, site / "model")
        print(f"dry run: the page is in {site} (serve that folder and open it); nothing uploaded")
        return
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    # The page names the model's exact revision, so a browser's cached copy is never stale.
    site = assemble(out, model_dir, "", mb, args.space, args.model_repo, args.model_note)
    record_examples(model, site, args.vocoder, args.vocoder_generator, args.device)
    commit = upload_model(api, model_dir, args.model_repo)
    model_url = f"https://huggingface.co/{args.model_repo}/resolve/{commit}/"
    (site / "site.json").write_text(json.dumps({"model": model_url, "model_mb": mb}), encoding="utf-8")
    publish_space(api, site, args.space)
    check_live(api, args.space, model_url, args.wait_minutes)
    print(f"\nDone: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
