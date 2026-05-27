#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def metrics_for_file(path: Path, setting: str) -> dict:
    data = np.load(path)

    obs = data["obs_states"].astype(np.float32)
    true = data["true_states"].astype(np.float32)

    pos_err = np.linalg.norm(obs[..., 0:2] - true[..., 0:2], axis=-1)
    vel_err = np.linalg.norm(obs[..., 2:4] - true[..., 2:4], axis=-1)
    radius_err = np.abs(obs[..., 5] - true[..., 5])

    first_pos_err = pos_err[:, 0].mean()
    final_pos_err = pos_err[:, -1].mean()

    return {
        "setting": setting,
        "file": str(path),
        "num_sequences": obs.shape[0],
        "sequence_length": obs.shape[1],
        "num_objects": obs.shape[2],
        "pos_ade": float(pos_err.mean()),
        "pos_fde": float(pos_err[:, -1].mean()),
        "first_frame_pos_err": float(first_pos_err),
        "final_frame_pos_err": float(final_pos_err),
        "vel_error": float(vel_err.mean()),
        "radius_mae": float(radius_err.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_csv", default="paper_tables/visual_state_quality.csv")
    args = parser.parse_args()

    candidates = [
        ("smoothed_keypoint", Path("data/processed/noisy_keypoint_phase4_smooth/test.npz")),
        ("rendered_detector", Path("data/processed/rendered_detector_phase5/test.npz")),
        ("cnn_detector", Path("data/processed/cnn_detector_phase5/test.npz")),
        ("heatmap_detector", Path("data/processed/heatmap_detector_phase5/test.npz")),
        ("savi_hinted", Path("data/processed/savi_hinted_phase5/test.npz")),
        ("savi_hinted_v2", Path("data/processed/savi_hinted_v2_phase5/test.npz")),
    ]

    rows = []

    for setting, path in candidates:
        if path.exists():
            rows.append(metrics_for_file(path, setting))
        else:
            print(f"[missing] {path}")

    df = pd.DataFrame(rows)
    df = df.sort_values("pos_ade")

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
