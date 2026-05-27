#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def safe_shape(path: Path):
    try:
        arr = np.load(path, allow_pickle=True)
        return arr.shape, arr.dtype
    except Exception as e:
        return f"error: {e}", None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/external/cophy")
    parser.add_argument("--max_items", type=int, default=30)
    args = parser.parse_args()

    root = Path(args.root)

    if not root.exists():
        raise SystemExit(f"Missing root: {root}")

    states = sorted(root.rglob("states.npy"))
    rgbs = sorted(root.rglob("rgb.mp4"))
    segms = sorted(root.rglob("segm.mp4"))
    bboxes = sorted(root.rglob("bboxes.npy"))
    confs = sorted(root.rglob("confounders.npy"))

    print(f"[root] {root}")
    print(f"[states.npy] {len(states)}")
    print(f"[rgb.mp4] {len(rgbs)}")
    print(f"[segm.mp4] {len(segms)}")
    print(f"[bboxes.npy] {len(bboxes)}")
    print(f"[confounders.npy] {len(confs)}")

    print("\n[first states]")
    for path in states[: args.max_items]:
        shape, dtype = safe_shape(path)
        print(f"{path} shape={shape} dtype={dtype}")

    print("\n[first rgb videos]")
    for path in rgbs[: args.max_items]:
        print(path)

    print("\n[first confounders]")
    for path in confs[: args.max_items]:
        shape, dtype = safe_shape(path)
        print(f"{path} shape={shape} dtype={dtype}")


if __name__ == "__main__":
    main()
