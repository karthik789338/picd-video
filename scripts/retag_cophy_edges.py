#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def sparse_event_edges(
    states: np.ndarray,
    edge_radius: float,
    k_nearest: int,
    require_approaching: bool,
):
    s, t, n, _ = states.shape
    edges = np.zeros((s, t - 1, n, n), dtype=np.float32)

    for seq in range(s):
        for step in range(t - 1):
            pos = states[seq, step, :, 0:2]
            vel = states[seq, step, :, 2:4]

            dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
            np.fill_diagonal(dist, np.inf)

            for i in range(n):
                nearest = np.argsort(dist[i])[:k_nearest]

                for j in nearest:
                    if dist[i, j] > edge_radius:
                        continue

                    if require_approaching:
                        rel_pos = pos[j] - pos[i]
                        rel_vel = vel[j] - vel[i]
                        approaching = float(np.dot(rel_pos, rel_vel)) < 0.0
                        if not approaching:
                            continue

                    edges[seq, step, i, j] = 1.0
                    edges[seq, step, j, i] = 1.0

    return edges


def retag_split(path: Path, edge_radius: float, k_nearest: int, require_approaching: bool):
    data = np.load(path)
    states = data["states"].astype(np.float32)

    edges = sparse_event_edges(
        states,
        edge_radius=edge_radius,
        k_nearest=k_nearest,
        require_approaching=require_approaching,
    )

    np.savez_compressed(
        path,
        states=states,
        edges=edges,
    )

    print(f"[retagged] {path} edge_rate={edges.mean():.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed/cophy/ballsCF_9_v2")
    parser.add_argument("--edge_radius", type=float, default=0.24)
    parser.add_argument("--k_nearest", type=int, default=4)
    parser.add_argument("--require_approaching", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    for split in ["train", "val", "test"]:
        retag_split(
            data_dir / f"{split}.npz",
            edge_radius=args.edge_radius,
            k_nearest=args.k_nearest,
            require_approaching=args.require_approaching,
        )

    cf_path = data_dir / "counterfactual_test.npz"
    cf = np.load(cf_path)

    ab_states = cf["ab_states"].astype(np.float32)
    cd_states = cf["cd_states"].astype(np.float32)

    ab_edges = sparse_event_edges(
        ab_states,
        edge_radius=args.edge_radius,
        k_nearest=args.k_nearest,
        require_approaching=args.require_approaching,
    )

    cd_edges = sparse_event_edges(
        cd_states,
        edge_radius=args.edge_radius,
        k_nearest=args.k_nearest,
        require_approaching=args.require_approaching,
    )

    np.savez_compressed(
        cf_path,
        ab_states=ab_states,
        ab_edges=ab_edges,
        cd_states=cd_states,
        cd_edges=cd_edges,
    )

    print(f"[retagged] {cf_path} ab_rate={ab_edges.mean():.6f} cd_rate={cd_edges.mean():.6f}")

    meta_path = data_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        meta = {}

    meta.update(
        {
            "retagged": True,
            "edge_radius": args.edge_radius,
            "k_nearest": args.k_nearest,
            "require_approaching": args.require_approaching,
            "retag_ab_edge_rate": float(ab_edges.mean()),
            "retag_cd_edge_rate": float(cd_edges.mean()),
        }
    )

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[saved] {meta_path}")


if __name__ == "__main__":
    main()
