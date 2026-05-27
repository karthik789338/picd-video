#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def moving_average_positions(pos: np.ndarray, window: int = 5) -> np.ndarray:
    """
    pos: [S, T, N, 2]
    Simple temporal smoothing over T.
    """
    if window <= 1:
        return pos

    pad = window // 2
    padded = np.pad(
        pos,
        pad_width=((0, 0), (pad, pad), (0, 0), (0, 0)),
        mode="edge",
    )

    smoothed = np.zeros_like(pos)

    for t in range(pos.shape[1]):
        smoothed[:, t] = padded[:, t : t + window].mean(axis=1)

    return smoothed


def central_difference_velocity(pos: np.ndarray, dt: float) -> np.ndarray:
    """
    pos: [S, T, N, 2]
    returns velocity [S, T, N, 2]
    """
    vel = np.zeros_like(pos)

    vel[:, 1:-1] = (pos[:, 2:] - pos[:, :-2]) / (2.0 * dt)
    vel[:, 0] = (pos[:, 1] - pos[:, 0]) / dt
    vel[:, -1] = (pos[:, -1] - pos[:, -2]) / dt

    return vel


def build_noisy_observations(
    true_states: np.ndarray,
    dt: float,
    pos_noise_std: float,
    vel_noise_std: float,
    dropout_prob: float,
    box_size: float,
    smooth_window: int,
    velocity_clip: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    obs = true_states.copy().astype(np.float32)

    true_pos = obs[..., 0:2]
    radius = obs[..., 5:6]

    pos_noisy = true_pos + rng.normal(
        loc=0.0,
        scale=pos_noise_std,
        size=true_pos.shape,
    ).astype(np.float32)

    if dropout_prob > 0:
        s, t, n, _ = pos_noisy.shape
        dropout = rng.random((s, t, n)) < dropout_prob
        dropout[:, 0, :] = False

        for seq in range(s):
            for step in range(1, t):
                for obj in range(n):
                    if dropout[seq, step, obj]:
                        pos_noisy[seq, step, obj] = pos_noisy[seq, step - 1, obj]

    pos_noisy = np.clip(
        pos_noisy,
        radius,
        box_size - radius,
    )

    pos_smooth = moving_average_positions(
        pos_noisy,
        window=smooth_window,
    )

    pos_smooth = np.clip(
        pos_smooth,
        radius,
        box_size - radius,
    )

    vel_est = central_difference_velocity(
        pos_smooth,
        dt=float(dt),
    )

    if vel_noise_std > 0:
        vel_est = vel_est + rng.normal(
            loc=0.0,
            scale=vel_noise_std,
            size=vel_est.shape,
        ).astype(np.float32)

    if velocity_clip > 0:
        vel_est = np.clip(
            vel_est,
            -float(velocity_clip),
            float(velocity_clip),
        )

    obs[..., 0:2] = pos_smooth
    obs[..., 2:4] = vel_est

    # Phase 4A-Fix keeps object attributes clean.
    obs[..., 4:6] = true_states[..., 4:6]

    return obs.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--src_dir", default=None)
    parser.add_argument("--out_dir", default="data/processed/noisy_keypoint_phase4_smooth")
    parser.add_argument("--pos_noise_std", type=float, default=0.005)
    parser.add_argument("--vel_noise_std", type=float, default=0.002)
    parser.add_argument("--dropout_prob", type=float, default=0.01)
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--velocity_clip", type=float, default=1.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    src_dir = Path(args.src_dir or cfg["data"].get("clean_out_dir", cfg["data"]["out_dir"]))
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
            smooth_window=args.smooth_window,
            velocity_clip=args.velocity_clip,
            seed=int(cfg.get("seed", 42)) + 2000 + split_idx,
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

    print("[done] smoothed noisy keypoint-style Phase 4A-Fix data ready")


if __name__ == "__main__":
    main()
