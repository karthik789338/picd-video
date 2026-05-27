#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed/cophy/ballsCF_9_v2")
    parser.add_argument("--target", type=float, default=0.06)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    train = np.load(data_dir / "train.npz")
    cf = np.load(data_dir / "counterfactual_test.npz")

    ab_train = train["states"].astype(np.float32)
    cd_test = cf["cd_states"].astype(np.float32)

    rows = []

    for edge_radius in [0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.30, 0.35, 0.40]:
        for k_nearest in [2, 3, 4, 5, 8]:
            for require_approaching in [True, False]:
                ab_edges = sparse_event_edges(
                    ab_train,
                    edge_radius=edge_radius,
                    k_nearest=k_nearest,
                    require_approaching=require_approaching,
                )

                cd_edges = sparse_event_edges(
                    cd_test,
                    edge_radius=edge_radius,
                    k_nearest=k_nearest,
                    require_approaching=require_approaching,
                )

                ab_rate = float(ab_edges.mean())
                cd_rate = float(cd_edges.mean())
                avg_rate = 0.5 * (ab_rate + cd_rate)

                rows.append(
                    {
                        "edge_radius": edge_radius,
                        "k_nearest": k_nearest,
                        "require_approaching": require_approaching,
                        "ab_rate": ab_rate,
                        "cd_rate": cd_rate,
                        "avg_rate": avg_rate,
                        "target_gap": abs(avg_rate - args.target),
                    }
                )

    df = pd.DataFrame(rows)
    df = df.sort_values("target_gap")

    out_path = data_dir / "edge_param_sweep.csv"
    df.to_csv(out_path, index=False)

    print(df.head(30).to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
