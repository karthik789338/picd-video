#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def build_noisy_observations(
    true_states: np.ndarray,
    dt: float,
    pos_noise_std: float,
    vel_noise_std: float,
    dropout_prob: float,
    box_size: float,
    seed: int,
) -> np.ndarray:
    """
    Convert clean oracle states into noisy keypoint-style observations.

    true_states: [S, T, N, 6]
    state dims: x, y, vx, vy, mass, radius

    We simulate:
    1. noisy object centers;
    2. finite-difference velocity estimates;
    3. occasional keypoint dropout using previous observation carry-forward.
    """
    rng = np.random.default_rng(seed)

    obs = true_states.copy().astype(np.float32)

    pos = obs[..., 0:2]
    radius = obs[..., 5:6]

    noise = rng.normal(
        loc=0.0,
        scale=pos_noise_std,
        size=pos.shape,
    ).astype(np.float32)

    pos_noisy = pos + noise

    # Simulate dropout by carrying previous visible position.
    if dropout_prob > 0:
        s, t, n, _ = pos_noisy.shape
        dropout = rng.random((s, t, n)) < dropout_prob
        dropout[:, 0, :] = False

        for seq in range(s):
            for step in range(1, t):
                for obj in range(n):
                    if dropout[seq, step, obj]:
                        pos_noisy[seq, step, obj] = pos_noisy[seq, step - 1, obj]

    # Keep object centers inside the box.
    pos_noisy = np.clip(
        pos_noisy,
        radius,
        box_size - radius,
    )

    obs[..., 0:2] = pos_noisy

    # Velocity from noisy finite differences.
    vel_est = np.zeros_like(obs[..., 2:4])
    vel_est[:, 1:] = (pos_noisy[:, 1:] - pos_noisy[:, :-1]) / float(dt)
    vel_est[:, 0] = vel_est[:, 1]

    if vel_noise_std > 0:
        vel_est = vel_est + rng.normal(
            loc=0.0,
            scale=vel_noise_std,
            size=vel_est.shape,
        ).astype(np.float32)

    obs[..., 2:4] = vel_est

    # Keep mass/radius clean for Phase 4A.
    # Later Phase 4B can infer or corrupt object attributes too.
    obs[..., 4:6] = true_states[..., 4:6]

    return obs.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--src_dir", default=None)
    parser.add_argument("--out_dir", default="data/processed/noisy_keypoint_phase4")
    parser.add_argument("--pos_noise_std", type=float, default=0.01)
    parser.add_argument("--vel_noise_std", type=float, default=0.01)
    parser.add_argument("--dropout_prob", type=float, default=0.03)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    src_dir = Path(args.src_dir or cfg["data"]["out_dir"])
    out_dir = Path(args.out_dir)
    ensure_dir(str(out_dir))

    dt = float(cfg["data"]["dt"])
    box_size = float(cfg["data"]["box_size"])

    for split_idx, split in enumerate(["train", "val", "test"]):
        src_path = src_dir / f"{split}.npz"
        data = np.load(src_path)

        true_states = data["states"].astype(np.float32)
        edges = data["edges"].astype(np.float32)

        obs_states = build_noisy_observations(
            true_states=true_states,
            dt=dt,
            pos_noise_std=args.pos_noise_std,
            vel_noise_std=args.vel_noise_std,
            dropout_prob=args.dropout_prob,
            box_size=box_size,
            seed=int(cfg.get("seed", 42)) + 1000 + split_idx,
        )

        out_path = out_dir / f"{split}.npz"

        np.savez_compressed(
            out_path,
            obs_states=obs_states,
            true_states=true_states,
            edges=edges,
        )

        print(
            f"[saved] {out_path} "
            f"obs={obs_states.shape} true={true_states.shape} edges={edges.shape}"
        )

    print("[done] noisy keypoint-style Phase 4 data ready")


if __name__ == "__main__":
    main()
