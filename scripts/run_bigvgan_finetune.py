"""Run a prepared BigVGAN fine-tuning for a fixed number of steps, keeping only the newest checkpoints.

    python scripts/prepare_bigvgan_finetune.py ... --out runs/bigvgan_gta     # writes train_command.sh
    python scripts/run_bigvgan_finetune.py runs/bigvgan_gta --steps 30000

BigVGAN's train.py has no step limit and never deletes a checkpoint. This runs its train_command.sh,
prunes old checkpoints as it goes (scripts/prune_checkpoints.py), and stops the training once a
generator at least --steps past the starting point has been saved. The target step is stored in the
folder, so after a disconnect the same command resumes from the newest checkpoint and stops at the
same place. It prints the path of the newest generator (g_XXXXXXXX) at the end.
"""
from __future__ import annotations

import argparse
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prune_checkpoints import prune  # noqa: E402

CKPT = re.compile(r"^(g|do)_(\d{8})$")


def saved_steps(folder: Path, prefix: str) -> list[int]:
    return sorted(int(m.group(2)) for p in folder.iterdir() if (m := CKPT.match(p.name)) and m.group(1) == prefix)


def starting_step(folder: Path) -> int:
    """The step training resumes from: the newest do_XXXXXXXX, else the pretrained optimizer state's."""
    done = saved_steps(folder, "do")
    if done:
        return done[-1]
    pre = folder / "bigvgan_discriminator_optimizer.pt"
    if not pre.exists():
        raise SystemExit(f"no checkpoint in {folder}: run scripts/prepare_bigvgan_finetune.py first")
    import torch
    return int(torch.load(pre, map_location="cpu", weights_only=False)["steps"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="the --out folder of prepare_bigvgan_finetune.py")
    ap.add_argument("--steps", type=int, required=True, help="fine-tuning steps in all (across resumes)")
    ap.add_argument("--keep", type=int, default=2, help="newest generator and discriminator files to keep")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between checks")
    ap.add_argument("--settle", type=float, default=60.0,
                    help="seconds a new checkpoint must stay unchanged before training is stopped")
    args = ap.parse_args()

    folder = Path(args.folder).resolve()
    target_file = folder / "target_step.txt"
    if target_file.exists():
        target = int(target_file.read_text().strip())
    else:
        target = starting_step(folder) + args.steps
        target_file.write_text(f"{target}\n")
    gens = saved_steps(folder, "g")
    if gens and gens[-1] >= target:
        print(f"[vocoder] already at step {gens[-1]} (target {target}): {folder / f'g_{gens[-1]:08d}'}")
        return
    print(f"[vocoder] training until step {target}; log: {folder / 'train.log'}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # stop the training too
    with open(folder / "train.log", "a") as log:
        proc = subprocess.Popen(["bash", str(folder / "train_command.sh")], stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            while proc.poll() is None:
                time.sleep(args.poll)
                prune(folder, args.keep)
                gens = saved_steps(folder, "g")
                # the discriminator file is written after the generator: a pair is complete once that has
                # stayed unchanged for --settle seconds
                complete = [s for s in gens if s >= target and (folder / f"do_{s:08d}").exists()
                            and time.time() - (folder / f"do_{s:08d}").stat().st_mtime > args.settle]
                if complete:
                    print(f"[vocoder] reached step {complete[0]}", flush=True)
                    break
                if gens:
                    print(f"[vocoder] newest checkpoint: step {gens[-1]} of {target}", flush=True)
        finally:
            if proc.poll() is None:
                os_kill(proc)
    prune(folder, args.keep, min_age=0.0)
    gens = saved_steps(folder, "g")
    if proc.returncode not in (None, 0, -signal.SIGTERM, -signal.SIGKILL) and (not gens or gens[-1] < target):
        tail = (folder / "train.log").read_text(errors="replace").splitlines()[-30:]
        raise SystemExit("[vocoder] training stopped with an error:\n" + "\n".join(tail))
    if gens:
        print(f"[vocoder] newest generator: {folder / f'g_{gens[-1]:08d}'}")


def os_kill(proc: subprocess.Popen) -> None:
    """Stop the training and its children (the bash wrapper starts python in its own session)."""
    import os
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


if __name__ == "__main__":
    main()
