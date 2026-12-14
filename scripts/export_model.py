"""Export a small inference checkpoint (averaged weights + config + metadata).

    python scripts/export_model.py runs/E_full/last.pt meiteilon_E.pt

The result is about a quarter of last.pt (no optimizer state, no raw weights)
and loads with meiteilon.synthesize / meiteilon.utils.load_model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meiteilon.utils import inference_state, load_checkpoint, load_model, save_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    ck = load_checkpoint(args.src)
    weights = ck.get("ema") if ck.get("ema") is not None else ck["model"]
    save_checkpoint(args.dst, inference_state(weights, ck["config"], ck["meta"], ck.get("step", 0)))
    load_model(args.dst)  # verify it loads
    size = Path(args.dst).stat().st_size / 1e6
    print(f"{args.dst}: step {ck.get('step', 0)}, {size:.1f} MB")


if __name__ == "__main__":
    main()
