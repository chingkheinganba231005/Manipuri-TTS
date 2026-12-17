"""Build the MeiteiLon demo Space with a given model and publish it on free "CPU basic" hardware.

    HF_WRITE_TOKEN=hf_... python scripts/build_space.py --model runs/polish/meiteilon_polished.pt \
        --space Chingkheinganba/meiteilon-tts

1. Copies the app of --source (a Space, or a local folder): app.py, the web page and the vendored BigVGAN
   inference code. Its copy of the meiteilon package is replaced by this repository's, so the code matches
   the model.
2. Seals the model with AES-256-GCM under a fresh random key, so the public Space holds only ciphertext.
   The key becomes the Space secret VOICE_KEY. It is never printed or written to disk.
3. Records the example clips again with the model, the way the app would say them.
4. Checks that the Space's own code opens the sealed model. Then, unless --dry_run: creates the Space on
   CPU basic if it does not exist, sets the secret, uploads, waits until the Space serves this model,
   and times one new sentence.

Run it again with another --model to update the Space: every run seals with a new key.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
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

OLD_SPACE = "Chingkheinganba/meiteilon"
AAD = b"MeiteiLon/1"            # the app's associated data for AES-GCM
STYLES = {"NEWS", "BOOK", "CONV", "HAPPY", "SAD", "SURPRISE"}
TEST_TEXT = "ꯑꯩꯈꯣꯏꯒꯤ ꯂꯩꯀꯥꯏ ꯑꯁꯤ ꯌꯥꯝꯅ ꯐꯖꯩ꯫"     # not one of the examples, so the Space has to synthesize it
SKIP = ["voice.enc", "static/samples/*", "release-*.txt", ".cache/*"]

# Run by the Space's own code (its folder first on sys.path): open the sealed model as app.py does.
CHECK = r"""
import base64, hashlib, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.getcwd())
import meiteilon
assert Path(meiteilon.__file__).resolve().is_relative_to(Path.cwd().resolve()), meiteilon.__file__
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from meiteilon.synthesize import MeiteiLonTTS
sealed = Path("voice.enc").read_bytes()
raw = AESGCM(base64.urlsafe_b64decode(os.environ.pop("VOICE_KEY"))).decrypt(sealed[:12], sealed[12:], b"MeiteiLon/1")
assert hashlib.sha256(raw).hexdigest() == os.environ["DIGEST"]
with tempfile.TemporaryDirectory() as tmp:
    f = Path(tmp) / "model.pt"
    f.write_bytes(raw)
    e = MeiteiLonTTS(f, vocoder=None, device="cpu")
assert set(e.speakers) == {"F", "M"}, e.speakers
assert set(os.environ["STYLES"].split()) <= set(e.styles), e.styles
assert e.calibration and e.default_style == "NEWS", ("calibration", e.default_style)
print("the Space's own code opens the sealed model")
"""


def fetch_source(source: str, out: Path, token: str | None) -> None:
    if out.exists():
        shutil.rmtree(out)
    if Path(source).is_dir():
        shutil.copytree(source, out, ignore=shutil.ignore_patterns("voice.enc", "samples", "release-*.txt",
                                                                   ".cache", "__pycache__", "bigvgan_generator.pt"))
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(source, repo_type="space", local_dir=out, token=token, ignore_patterns=SKIP)
    shutil.rmtree(out / ".cache", ignore_errors=True)
    for name in ("app.py", "README.md", "static/examples.json", "vocoder/config.json"):
        if not (out / name).is_file():
            raise SystemExit(f"{source} is not the MeiteiLon Space: no {name}")


def vendor_package(out: Path) -> int:
    """Replace the Space's copy of meiteilon/ by this repository's files, file for file."""
    files = sorted(p.relative_to(out) for p in (out / "meiteilon").rglob("*.py"))
    for rel in files:
        shutil.copyfile(ROOT / rel, out / rel)
    return len(files)


def seal(model: Path, out: Path) -> tuple[str, str]:
    """Write voice.enc; returns (VOICE_KEY, sha256 of the model file)."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    raw = model.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    key = AESGCM.generate_key(bit_length=256)
    nonce = os.urandom(12)
    (out / "voice.enc").write_bytes(nonce + AESGCM(key).encrypt(nonce, raw, AAD))
    app = (out / "app.py").read_text(encoding="utf-8")
    app, n = re.subn(r'^WEIGHTS = "[0-9a-f]{64}"$', f'WEIGHTS = "{digest}"', app, flags=re.M)
    if n != 1:
        raise SystemExit("app.py has no WEIGHTS line to update")
    (out / "app.py").write_text(app, encoding="utf-8")
    return base64.urlsafe_b64encode(key).decode(), digest


def check_sealed(out: Path, voice_key: str, digest: str) -> None:
    env = {**os.environ, "VOICE_KEY": voice_key, "DIGEST": digest, "STYLES": " ".join(sorted(STYLES)),
           "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, "-I", "-c", CHECK], cwd=out, env=env, check=True)


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    pcm = np.clip(np.round(samples * 32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(pcm.tobytes())


def record_examples(model: Path, out: Path, device: str | None) -> list[str]:
    """The app plays these files for its examples: say them as the app would (style NEWS, 32 steps)."""
    from meiteilon.synthesize import MeiteiLonTTS
    tts = MeiteiLonTTS(model, device=device)
    examples = json.loads((out / "static" / "examples.json").read_text(encoding="utf-8"))
    samples = out / "static" / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    made = []
    for i, text in enumerate(examples):
        for voice in ("F", "M"):
            wav, rate = tts(text, speaker=voice, style="NEWS", n_steps=32)
            write_wav(samples / f"{i}-{voice}.wav", wav, rate)
            made.append(f"{i}-{voice}.wav ({len(wav) / rate:.1f} s)")
    return made


def update_readme(out: Path, model_note: str) -> None:
    path = out / "README.md"
    text = path.read_text(encoding="utf-8")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    link = f"https://github.com/chingkheinganba231005/Manipuri-TTS/tree/{commit}" if commit else \
        "https://github.com/chingkheinganba231005/Manipuri-TTS"
    line = (f"- [MeiteiLon TTS]({link}) by chingkheinganba231005. The Space uses the inference code and {model_note}. "
            "The embedded MeiteiLon-BERT uses additional text from Manipuri Wikipedia (CC BY-SA).\n")
    text, n = re.subn(r"^- \[MeiteiLon TTS\]\([^)]*\)[^\n]*\n", line, text, flags=re.M)
    if n != 1:
        print("README.md: no model line found; left as it is")
    path.write_text(text, encoding="utf-8")


def check_token(token: str | None, space: str) -> None:
    """Fail before the build, not after it, if the token cannot create or update the Space."""
    if not token:
        raise SystemExit("set HF_WRITE_TOKEN to a Hugging Face token with write access")
    from huggingface_hub import HfApi
    me = HfApi(token=token).whoami()
    role = (me.get("auth") or {}).get("accessToken", {}).get("role")
    if role == "read":
        raise SystemExit("this Hugging Face token is read-only: make one with write access")
    owners = {me["name"].lower()} | {o["name"].lower() for o in me.get("orgs", [])}
    if space.split("/")[0].lower() not in owners:
        raise SystemExit(f"signed in as {me['name']}, who cannot write to {space}")
    print("signed in as", me["name"])


def space_url(api, space: str) -> str:
    host = getattr(api.space_info(space), "host", None)
    return host or "https://" + re.sub(r"[^a-z0-9-]", "-", space.replace("/", "-").lower()) + ".hf.space"


def publish(out: Path, space: str, voice_key: str, digest: str, token: str, wait_minutes: float) -> None:
    import requests
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    if not api.repo_exists(space, repo_type="space"):
        api.create_repo(space, repo_type="space", space_sdk="gradio", space_hardware="cpu-basic", private=False)
        print("created", space, "on CPU basic")
    api.add_space_secret(space, "VOICE_KEY", voice_key)
    api.upload_folder(repo_id=space, repo_type="space", folder_path=str(out), delete_patterns=["release-*.txt"],
                      commit_message="MeiteiLon voice " + digest[:12])
    runtime = api.get_space_runtime(space)
    if runtime.hardware not in (None, "cpu-basic") or runtime.requested_hardware not in (None, "cpu-basic"):
        api.request_space_hardware(space, "cpu-basic")
    page = f"https://huggingface.co/spaces/{space}"
    url = space_url(api, space)
    print("uploaded; waiting for the Space to build and load the model (5 to 15 minutes)", flush=True)
    deadline = time.time() + wait_minutes * 60
    while time.time() < deadline:
        stage = api.get_space_runtime(space).stage
        if stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"):
            raise SystemExit(f"the Space stopped with {stage}: see the Logs on {page}")
        try:
            health = requests.get(f"{url}/health", timeout=20).json()
        except (requests.RequestException, ValueError):
            health = {}
        print(f"\r  {stage:12s} {time.strftime('%H:%M:%S')}", end="", flush=True)
        if health.get("version") == digest[:12]:
            break
        time.sleep(20)
    else:
        print(f"\nnot serving the new model after {wait_minutes:.0f} minutes; check {page}")
        return
    print(f"\nthe Space serves the model {digest[:12]}: {page}")
    start = time.time()
    r = requests.post(f"{url}/speak", json={"text": TEST_TEXT, "voice": "F", "style": "NEWS"}, timeout=300)
    if r.status_code == 200 and r.content[:4] == b"RIFF":
        with wave.open(__import__("io").BytesIO(r.content)) as w:
            seconds = w.getnframes() / w.getframerate()
        print(f"one new sentence: {seconds:.1f} s of speech in {time.time() - start:.1f} s on the Space's CPU")
    else:
        print("test sentence failed:", r.status_code, r.text[:200])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="exported checkpoint (scripts/export_model.py), calibrated")
    ap.add_argument("--space", required=True, help="the Space to create or update, owner/name")
    ap.add_argument("--source", default=None,
                    help=f"Space or folder to take the app from (default: --space if it exists, else {OLD_SPACE})")
    ap.add_argument("--out", default="space_build", help="build folder")
    ap.add_argument("--model_note", default="the polished export of the full training run (step 150k, pause "
                                            "and pitch heads refitted, calibrated)")
    ap.add_argument("--device", default=None, help="for recording the examples")
    ap.add_argument("--wait_minutes", type=float, default=25)
    ap.add_argument("--dry_run", action="store_true", help="build and check, upload nothing")
    args = ap.parse_args()

    token = os.environ.get("HF_WRITE_TOKEN") or None
    if not args.dry_run:
        check_token(token, args.space)
    model, out = Path(args.model).resolve(), Path(args.out).resolve()
    if not model.is_file():
        raise SystemExit(f"no model at {model}")
    source = args.source
    if source is None:
        from huggingface_hub import HfApi
        source = args.space if HfApi(token=token).repo_exists(args.space, repo_type="space") else OLD_SPACE
    fetch_source(source, out, token)
    print(f"app from {source}; {vendor_package(out)} files of meiteilon/ from this repository")
    voice_key, digest = seal(model, out)
    print(f"sealed {model.name} ({model.stat().st_size / 1e6:.1f} MB, sha256 {digest[:12]}) with a new key")
    check_sealed(out, voice_key, digest)
    print("examples:", ", ".join(record_examples(model, out, args.device)))
    update_readme(out, args.model_note)
    for cache in list(out.rglob("__pycache__")):
        shutil.rmtree(cache)
    if args.dry_run:
        print("dry run: built in", out)
        return
    publish(out, args.space, voice_key, digest, token, args.wait_minutes)


if __name__ == "__main__":
    main()
