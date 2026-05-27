#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/processed/clevrer_route2/clevrer_route2_states.npz")
    parser.add_argument("--out_dir", default="data/processed/clevrer_route2_split")
    parser.add_argument("--train", type=int, default=350)
    parser.add_argument("--val", type=int, default=75)
    parser.add_argument("--test", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = np.load(args.src)

    states = data["states"].astype(np.float32)
    edges = data["edges"].astype(np.float32)

    n = states.shape[0]
    total = args.train + args.val + args.test

    if total > n:
        raise SystemExit(f"Requested {total} samples, but only found {n}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)[:total]

    splits = {
        "train": perm[: args.train],
        "val": perm[args.train : args.train + args.val],
        "test": perm[args.train + args.val : total],
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, idx in splits.items():
        out_path = out_dir / f"{split}.npz"

        np.savez_compressed(
            out_path,
            states=states[idx],
            edges=edges[idx],
        )

        print(f"[saved] {out_path} states={states[idx].shape} edges={edges[idx].shape}")

    print("[done] CLEVRER Route 2 split ready")


if __name__ == "__main__":
    main()
