"""Keep only the newest BigVGAN checkpoints while vocoder fine-tuning runs.

BigVGAN's train.py never deletes a checkpoint: at every --checkpoint_interval
it writes g_XXXXXXXX (generator, about 0.45 GB) and do_XXXXXXXX
(discriminators and optimizer states, about 1.5 GB for the 24 kHz model).
Run this beside the training to keep the newest few of each:

    python scripts/prune_checkpoints.py runs/bigvgan_gt --keep 2 --watch 600 &

Without --watch it prunes once and exits. Files modified in the last two
minutes are never touched (they may still be being written), and the
pretrained bigvgan_*.pt files are left alone.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

PATTERN = re.compile(r"^(g|do)_(\d{8})$")


def prune(folder: Path, keep: int, min_age: float = 120.0) -> list[Path]:
    if keep < 1:
        raise ValueError("keep must be at least 1")
    removed = []
    now = time.time()
    for prefix in ("g", "do"):
        files = []
        for p in folder.iterdir():
            m = PATTERN.match(p.name)
            if m and m.group(1) == prefix:
                files.append((int(m.group(2)), p))
        files.sort()
        for _, p in files[:-keep]:
            if now - p.stat().st_mtime >= min_age:
                p.unlink()
                removed.append(p)
    return removed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="BigVGAN checkpoint folder (--checkpoint_path)")
    ap.add_argument("--keep", type=int, default=2, help="newest generator and discriminator files to keep")
    ap.add_argument("--watch", type=float, default=0, help="repeat every this many seconds (0: once)")
    args = ap.parse_args()
    folder = Path(args.folder)
    while True:
        for p in prune(folder, args.keep):
            print(f"removed {p}", flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
