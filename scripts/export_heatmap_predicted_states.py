#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.heatmap_state_encoder import HeatmapObjectStateEncoder
from src.training.train_utils import get_device
from src.utils.config import ensure_dir, load_config


class RenderedSequenceDataset(Dataset):
    def __init__(self, path: str):
        data = np.load(Path(path))

        self.videos = data["videos"]
        self.true_states = data["true_states"].astype(np.float32)
        self.edges = data["edges"].astype(np.float32)

    def __len__(self):
        return self.videos.shape[0]

    def __getitem__(self, idx):
        video = self.videos[idx].astype(np.float32) / 255.0
        video = np.transpose(video, (0, 3, 1, 2))

        return {
            "video": torch.from_numpy(video).float(),
            "true_states": torch.from_numpy(self.true_states[idx]).float(),
            "edges": torch.from_numpy(self.edges[idx]).float(),
        }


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


@torch.no_grad()
def export_split(
    model,
    src_path: Path,
    out_path: Path,
    device,
    cfg: dict,
):
    ds = RenderedSequenceDataset(str(src_path))

    loader = DataLoader(
        ds,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    all_obs = []
    all_true = []
    all_edges = []

    dt = float(cfg["data"]["dt"])
    smooth_window = int(cfg.get("rendering", {}).get("smooth_window", 5))
    velocity_clip = float(cfg.get("rendering", {}).get("velocity_clip", 1.0))

    model.eval()

    for batch in tqdm(loader, leave=False):
        videos = batch["video"].to(device)
        true_states = batch["true_states"].numpy().astype(np.float32)
        edges = batch["edges"].numpy().astype(np.float32)

        b, t, c, h, w = videos.shape

        flat = videos.reshape(b * t, c, h, w)
        out = model(flat)
        pred = out["state"].cpu().numpy().astype(np.float32)
        pred = pred.reshape(b, t, pred.shape[1], pred.shape[2])

        obs = np.zeros_like(true_states, dtype=np.float32)

        # x, y from heatmap soft-argmax
        obs[..., 0:2] = pred[..., 0:2]

        # mass copied from simulator for Phase 5C
        obs[..., 4] = true_states[..., 4]

        # radius from heatmap model
        obs[..., 5] = pred[..., 2]

        pos_smooth = moving_average_positions(
            obs[..., 0:2],
            window=smooth_window,
        )

        vel_est = central_difference_velocity(
            pos_smooth,
            dt=dt,
        )

        if velocity_clip > 0:
            vel_est = np.clip(
                vel_est,
                -velocity_clip,
                velocity_clip,
            )

        obs[..., 0:2] = pos_smooth
        obs[..., 2:4] = vel_est

        all_obs.append(obs)
        all_true.append(true_states)
        all_edges.append(edges)

    obs_states = np.concatenate(all_obs, axis=0)
    true_states = np.concatenate(all_true, axis=0)
    edges = np.concatenate(all_edges, axis=0)

    np.savez_compressed(
        out_path,
        obs_states=obs_states,
        true_states=true_states,
        edges=edges,
    )

    print(
        f"[saved] {out_path} "
        f"obs_states={obs_states.shape} true_states={true_states.shape} edges={edges.shape}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    device = get_device(cfg["vision"].get("device", "auto"))
    print(f"[device] {device}")

    model = HeatmapObjectStateEncoder(
        num_objects=int(cfg["data"]["num_objects"]),
        hidden_dim=int(cfg["vision"].get("hidden_dim", 128)),
        temperature=float(cfg["vision"].get("temperature", 0.5)),
    ).to(device)

    if args.checkpoint is None:
        ckpt_path = Path(cfg["vision"]["checkpoint_dir"]) / "heatmap_visual_encoder_best.pt"
    else:
        ckpt_path = Path(args.checkpoint)

    ckpt = torch.load(
        ckpt_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(ckpt["model_state"])

    print(f"[loaded] {ckpt_path}")

    rendered_dir = Path(cfg["data"]["rendered_dir"])
    out_dir = Path(cfg["data"]["out_dir"])
    ensure_dir(str(out_dir))

    for split in ["train", "val", "test"]:
        print(f"[export] split={split}")

        export_split(
            model=model,
            src_path=rendered_dir / f"{split}.npz",
            out_path=out_dir / f"{split}.npz",
            device=device,
            cfg=cfg,
        )

    print("[done] heatmap-predicted object states exported")


if __name__ == "__main__":
    main()
