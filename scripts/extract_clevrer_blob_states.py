#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
from tqdm import tqdm


def read_video_frames(
    path: str,
    num_frames: int = 40,
    resize: int = 64,
) -> np.ndarray:
    reader = imageio.get_reader(path)

    frames = []
    try:
        for frame in reader:
            frame = np.asarray(frame)
            if frame.ndim == 2:
                frame = np.stack([frame, frame, frame], axis=-1)
            frame = frame[..., :3]
            frame = cv2.resize(frame, (resize, resize), interpolation=cv2.INTER_AREA)
            frames.append(frame.astype(np.uint8))
    finally:
        reader.close()

    if len(frames) == 0:
        raise RuntimeError(f"No frames read from {path}")

    # Uniform temporal sampling.
    idxs = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    sampled = np.stack([frames[i] for i in idxs], axis=0)

    return sampled


def hsv_object_mask(frame: np.ndarray) -> np.ndarray:
    """
    Segment saturated colored objects from CLEVRER-like synthetic videos.

    CLEVRER objects are colored simple shapes on a gray-ish background.
    This mask is intentionally simple and annotation-free.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    h, s, v = cv2.split(hsv)

    # Saturation threshold catches colored objects.
    mask = (s > 45) & (v > 40)

    mask = mask.astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def connected_components(frame: np.ndarray, min_area: int = 12):
    mask = hsv_object_mask(frame)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    comps = []

    h, w = mask.shape

    for label in range(1, num_labels):
        x, y, bw, bh, area = stats[label]

        if area < min_area:
            continue

        cx, cy = centroids[label]

        radius = np.sqrt(area / np.pi)

        comps.append(
            {
                "cx": float(cx) / float(w - 1),
                "cy": float(cy) / float(h - 1),
                "radius": float(radius) / float(min(h, w)),
                "area": float(area),
                "bbox": [int(x), int(y), int(bw), int(bh)],
            }
        )

    return comps


def greedy_track_components(
    frame_components: list[list[dict]],
    num_objects: int,
    max_dist: float = 0.25,
) -> np.ndarray:
    """
    Returns states [T, N, 6]:
      x, y, vx, vy, pseudo_mass, radius

    Track IDs are maintained by nearest-neighbor matching.
    """
    t_steps = len(frame_components)

    states = np.zeros((t_steps, num_objects, 6), dtype=np.float32)
    visible = np.zeros((t_steps, num_objects), dtype=bool)

    # Initialize from first frame with largest components.
    first = sorted(frame_components[0], key=lambda c: c["area"], reverse=True)[:num_objects]

    for obj_idx, comp in enumerate(first):
        states[0, obj_idx, 0] = comp["cx"]
        states[0, obj_idx, 1] = comp["cy"]
        states[0, obj_idx, 4] = 1.0
        states[0, obj_idx, 5] = comp["radius"]
        visible[0, obj_idx] = True

    # If fewer than N at first frame, initialize missing at zeros and fill later.
    for t in range(1, t_steps):
        comps = frame_components[t]
        used = set()

        prev_pos = states[t - 1, :, 0:2].copy()

        # Carry previous state first.
        states[t] = states[t - 1]

        for obj_idx in range(num_objects):
            best_j = None
            best_d = float("inf")

            for j, comp in enumerate(comps):
                if j in used:
                    continue

                pos = np.array([comp["cx"], comp["cy"]], dtype=np.float32)
                d = float(np.linalg.norm(pos - prev_pos[obj_idx]))

                if d < best_d:
                    best_d = d
                    best_j = j

            if best_j is not None and best_d <= max_dist:
                comp = comps[best_j]
                used.add(best_j)

                states[t, obj_idx, 0] = comp["cx"]
                states[t, obj_idx, 1] = comp["cy"]
                states[t, obj_idx, 5] = comp["radius"]
                states[t, obj_idx, 4] = 1.0
                visible[t, obj_idx] = True

        # Add unassigned large components to invisible tracks, if any.
        for j, comp in enumerate(comps):
            if j in used:
                continue

            invisible = np.where(~visible[t])[0]
            if len(invisible) == 0:
                break

            obj_idx = int(invisible[0])
            states[t, obj_idx, 0] = comp["cx"]
            states[t, obj_idx, 1] = comp["cy"]
            states[t, obj_idx, 5] = comp["radius"]
            states[t, obj_idx, 4] = 1.0
            visible[t, obj_idx] = True

    return states


def smooth_positions(pos: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1:
        return pos

    pad = window // 2

    padded = np.pad(
        pos,
        pad_width=((pad, pad), (0, 0), (0, 0)),
        mode="edge",
    )

    out = np.zeros_like(pos)

    for t in range(pos.shape[0]):
        out[t] = padded[t : t + window].mean(axis=0)

    return out


def add_velocity(states: np.ndarray, dt: float, smooth_window: int, velocity_clip: float) -> np.ndarray:
    pos = smooth_positions(states[..., 0:2], window=smooth_window)

    vel = np.zeros_like(pos)
    vel[1:-1] = (pos[2:] - pos[:-2]) / (2.0 * dt)
    vel[0] = (pos[1] - pos[0]) / dt
    vel[-1] = (pos[-1] - pos[-2]) / dt

    if velocity_clip > 0:
        vel = np.clip(vel, -velocity_clip, velocity_clip)

    states[..., 0:2] = pos
    states[..., 2:4] = vel

    return states


def pseudo_edges_from_states(states: np.ndarray, margin: float = 0.03) -> np.ndarray:
    t_steps, n, _ = states.shape

    edges = np.zeros((t_steps - 1, n, n), dtype=np.float32)

    for t in range(t_steps - 1):
        pos = states[t, :, 0:2]
        radius = states[t, :, 5]

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue

                dist = float(np.linalg.norm(pos[i] - pos[j]))
                limit = float(radius[i] + radius[j] + margin)

                if dist <= limit:
                    edges[t, i, j] = 1.0

    return edges


def extract_one_video(
    video_path: str,
    num_frames: int,
    image_size: int,
    num_objects: int,
    dt: float,
    smooth_window: int,
    velocity_clip: float,
    edge_margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    frames = read_video_frames(
        video_path,
        num_frames=num_frames,
        resize=image_size,
    )

    components = [connected_components(frame) for frame in frames]

    states = greedy_track_components(
        components,
        num_objects=num_objects,
    )

    states = add_velocity(
        states,
        dt=dt,
        smooth_window=smooth_window,
        velocity_clip=velocity_clip,
    )

    edges = pseudo_edges_from_states(
        states,
        margin=edge_margin,
    )

    return states, edges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/clevrer_route2/video_manifest.csv")
    parser.add_argument("--out_dir", default="data/processed/clevrer_route2")
    parser.add_argument("--num_frames", type=int, default=40)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--num_objects", type=int, default=4)
    parser.add_argument("--dt", type=float, default=0.125)
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument("--velocity_clip", type=float, default=2.0)
    parser.add_argument("--edge_margin", type=float, default=0.03)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)

    states_all = []
    edges_all = []
    kept_rows = []

    for _, row in tqdm(manifest.iterrows(), total=len(manifest)):
        video_path = row["video_path"]

        try:
            states, edges = extract_one_video(
                video_path=video_path,
                num_frames=args.num_frames,
                image_size=args.image_size,
                num_objects=args.num_objects,
                dt=args.dt,
                smooth_window=args.smooth_window,
                velocity_clip=args.velocity_clip,
                edge_margin=args.edge_margin,
            )

            states_all.append(states)
            edges_all.append(edges)
            kept_rows.append(row.to_dict())

        except Exception as e:
            print(f"[skip] {video_path}: {e}")

    if not states_all:
        raise SystemExit("No videos processed successfully.")

    states_all = np.stack(states_all, axis=0)
    edges_all = np.stack(edges_all, axis=0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_dir / "clevrer_route2_states.npz",
        states=states_all.astype(np.float32),
        edges=edges_all.astype(np.float32),
    )

    pd.DataFrame(kept_rows).to_csv(out_dir / "clevrer_route2_kept_manifest.csv", index=False)

    print(f"[saved] {out_dir / 'clevrer_route2_states.npz'} states={states_all.shape} edges={edges_all.shape}")
    print(f"[saved] {out_dir / 'clevrer_route2_kept_manifest.csv'}")


if __name__ == "__main__":
    main()
