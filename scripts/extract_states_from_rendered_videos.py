#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def moving_average_positions(pos: np.ndarray, window: int = 5) -> np.ndarray:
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
    vel = np.zeros_like(pos)

    vel[:, 1:-1] = (pos[:, 2:] - pos[:, :-2]) / (2.0 * dt)
    vel[:, 0] = (pos[:, 1] - pos[:, 0]) / dt
    vel[:, -1] = (pos[:, -1] - pos[:, -2]) / dt

    return vel


def extract_centers_and_radii(
    videos: np.ndarray,
    colors: np.ndarray,
    true_states: np.ndarray,
    color_threshold: float = 40.0,
) -> np.ndarray:
    """
    videos: [S, T, H, W, 3]
    colors: [N, 3]

    Returns obs_states: [S, T, N, 6]

    We estimate:
      x, y from color mask centroid
      radius from mask area

    We keep mass from the simulator for Phase 5A because mass is not
    identifiable from a single frame appearance in this synthetic setup.
    """
    s, t_steps, h, w, _ = videos.shape
    n = colors.shape[0]

    obs = np.zeros_like(true_states, dtype=np.float32)

    # keep true mass as latent physical attribute for now
    obs[..., 4] = true_states[..., 4]

    last_pos = true_states[:, 0, :, 0:2].copy()
    last_radius = true_states[:, 0, :, 5].copy()

    yy, xx = np.mgrid[0:h, 0:w]

    threshold_sq = float(color_threshold) ** 2

    for seq in range(s):
        for step in range(t_steps):
            frame = videos[seq, step].astype(np.float32)

            for obj in range(n):
                color = colors[obj].astype(np.float32)

                dist_sq = np.sum((frame - color[None, None, :]) ** 2, axis=-1)
                mask = dist_sq <= threshold_sq

                area = int(mask.sum())

                if area > 0:
                    cx = float(xx[mask].mean()) / float(w - 1)
                    cy = float(yy[mask].mean()) / float(h - 1)

                    radius_px = np.sqrt(area / np.pi)
                    radius_norm = radius_px / float(min(h, w))

                    last_pos[seq, obj, 0] = cx
                    last_pos[seq, obj, 1] = cy
                    last_radius[seq, obj] = radius_norm

                obs[seq, step, obj, 0:2] = last_pos[seq, obj]
                obs[seq, step, obj, 5] = last_radius[seq, obj]

        if (seq + 1) % 250 == 0:
            print(f"  extracted {seq + 1}/{s}")

    return obs.astype(np.float32)


def process_split(
    src_path: Path,
    out_path: Path,
    dt: float,
    color_threshold: float,
    smooth_window: int,
    velocity_clip: float,
) -> None:
    data = np.load(src_path)

    videos = data["videos"]
    true_states = data["true_states"].astype(np.float32)
    edges = data["edges"].astype(np.float32)
    colors = data["colors"].astype(np.uint8)

    obs = extract_centers_and_radii(
        videos=videos,
        colors=colors,
        true_states=true_states,
        color_threshold=color_threshold,
    )

    pos_smooth = moving_average_positions(
        obs[..., 0:2],
        window=smooth_window,
    )

    vel_est = central_difference_velocity(
        pos_smooth,
        dt=float(dt),
    )

    if velocity_clip > 0:
        vel_est = np.clip(
            vel_est,
            -float(velocity_clip),
            float(velocity_clip),
        )

    obs[..., 0:2] = pos_smooth
    obs[..., 2:4] = vel_est

    np.savez_compressed(
        out_path,
        obs_states=obs,
        true_states=true_states,
        edges=edges,
    )

    print(
        f"[saved] {out_path} "
        f"obs_states={obs.shape} true_states={true_states.shape} edges={edges.shape}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--src_dir", default="data/processed/rendered_phase5")
    parser.add_argument("--out_dir", default="data/processed/rendered_detector_phase5")
    parser.add_argument("--color_threshold", type=float, default=40.0)
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--velocity_clip", type=float, default=1.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(str(out_dir))

    dt = float(cfg["data"]["dt"])

    for split in ["train", "val", "test"]:
        print(f"[extract] split={split}")

        process_split(
            src_path=src_dir / f"{split}.npz",
            out_path=out_dir / f"{split}.npz",
            dt=dt,
            color_threshold=args.color_threshold,
            smooth_window=args.smooth_window,
            velocity_clip=args.velocity_clip,
        )

    print("[done] rendered-video extracted object states ready")


if __name__ == "__main__":
    main()
