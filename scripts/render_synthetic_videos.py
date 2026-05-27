#!/usr/bin/env python
from __future__ import annotations

import argparse
import colorsys
from pathlib import Path

import numpy as np

from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def make_colors(n: int) -> np.ndarray:
    base = [
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
        [210, 245, 60],
    ]

    if n <= len(base):
        return np.array(base[:n], dtype=np.uint8)

    colors = []
    for i in range(n):
        h = i / max(n, 1)
        r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
        colors.append([int(255 * r), int(255 * g), int(255 * b)])

    return np.array(colors, dtype=np.uint8)


def draw_sequence(
    states: np.ndarray,
    image_size: int,
    colors: np.ndarray,
    bg_value: int = 0,
    bg_noise_std: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """
    states: [T, N, 6]
    returns video: [T, H, W, 3]
    """
    rng = np.random.default_rng(seed)

    t_steps, n, _ = states.shape
    h = w = image_size

    yy, xx = np.mgrid[0:h, 0:w]

    video = np.zeros((t_steps, h, w, 3), dtype=np.uint8)

    for t in range(t_steps):
        frame = np.full((h, w, 3), bg_value, dtype=np.float32)

        if bg_noise_std > 0:
            frame += rng.normal(
                loc=0.0,
                scale=bg_noise_std,
                size=frame.shape,
            ).astype(np.float32)

        # Draw larger objects first, smaller later.
        order = np.argsort(-states[t, :, 5])

        for obj in order:
            x_norm = float(states[t, obj, 0])
            y_norm = float(states[t, obj, 1])
            r_norm = float(states[t, obj, 5])

            cx = int(round(x_norm * (w - 1)))
            cy = int(round(y_norm * (h - 1)))
            rr = max(1, int(round(r_norm * min(h, w))))

            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= rr ** 2
            frame[mask] = colors[obj].astype(np.float32)

        frame = np.clip(frame, 0, 255).astype(np.uint8)
        video[t] = frame

    return video


def render_split(
    src_path: Path,
    out_path: Path,
    image_size: int,
    bg_value: int,
    bg_noise_std: float,
    seed: int,
) -> None:
    data = np.load(src_path)

    states = data["states"].astype(np.float32)
    edges = data["edges"].astype(np.float32)

    s, t, n, d = states.shape
    colors = make_colors(n)

    videos = np.zeros((s, t, image_size, image_size, 3), dtype=np.uint8)

    for idx in range(s):
        videos[idx] = draw_sequence(
            states=states[idx],
            image_size=image_size,
            colors=colors,
            bg_value=bg_value,
            bg_noise_std=bg_noise_std,
            seed=seed + idx,
        )

        if (idx + 1) % 250 == 0:
            print(f"  rendered {idx + 1}/{s}")

    np.savez_compressed(
        out_path,
        videos=videos,
        true_states=states,
        edges=edges,
        colors=colors,
    )

    print(
        f"[saved] {out_path} "
        f"videos={videos.shape} true_states={states.shape} edges={edges.shape}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--src_dir", default="data/processed/synthetic_oracle")
    parser.add_argument("--out_dir", default="data/processed/rendered_phase5")
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--bg_value", type=int, default=0)
    parser.add_argument("--bg_noise_std", type=float, default=0.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(str(out_dir))

    for split_idx, split in enumerate(["train", "val", "test"]):
        print(f"[render] split={split}")

        render_split(
            src_path=src_dir / f"{split}.npz",
            out_path=out_dir / f"{split}.npz",
            image_size=args.image_size,
            bg_value=args.bg_value,
            bg_noise_std=args.bg_noise_std,
            seed=seed + 5000 + split_idx * 100000,
        )

    print("[done] rendered raw-video Phase 5A data ready")


if __name__ == "__main__":
    main()
