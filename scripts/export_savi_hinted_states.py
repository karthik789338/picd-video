#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.savi_video_dataset import SAViRenderedVideoDataset
from src.models.savi_hinted_encoder import SAViHintedSlotEncoder
from src.training.train_utils import get_device
from src.utils.config import ensure_dir, load_config


def moving_average_positions(pos: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1:
        return pos

    pad = window // 2

    padded = np.pad(
        pos,
        pad_width=((0, 0), (pad, pad), (0, 0), (0, 0)),
        mode="edge",
    )

    out = np.zeros_like(pos)

    for t in range(pos.shape[1]):
        out[:, t] = padded[:, t : t + window].mean(axis=1)

    return out


def central_difference_velocity(pos: np.ndarray, dt: float) -> np.ndarray:
    vel = np.zeros_like(pos)

    vel[:, 1:-1] = (pos[:, 2:] - pos[:, :-2]) / (2.0 * dt)
    vel[:, 0] = (pos[:, 1] - pos[:, 0]) / dt
    vel[:, -1] = (pos[:, -1] - pos[:, -2]) / dt

    return vel


@torch.no_grad()
def export_split(model, split_path: Path, out_path: Path, device, cfg):
    ds = SAViRenderedVideoDataset(str(split_path), hint_noise_std=0.0)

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

    raw = np.load(split_path)
    true_edges_all = raw["edges"].astype(np.float32)

    dt = float(cfg["data"]["dt"])
    smooth_window = int(cfg.get("rendering", {}).get("smooth_window", 5))
    velocity_clip = float(cfg.get("rendering", {}).get("velocity_clip", 1.0))

    offset = 0

    for batch in tqdm(loader, leave=False):
        video = batch["video"].to(device)
        hints = batch["hints"].to(device)

        true_states = batch["true_states"].numpy().astype(np.float32)

        out = model(video, hints)
        pred = out["states"].cpu().numpy().astype(np.float32)

        b = pred.shape[0]

        obs = np.zeros_like(true_states, dtype=np.float32)

        obs[..., 0:2] = pred[..., 0:2]
        obs[..., 4] = true_states[..., 4]
        obs[..., 5] = pred[..., 2]

        pos_smooth = moving_average_positions(obs[..., 0:2], window=smooth_window)
        vel = central_difference_velocity(pos_smooth, dt=dt)

        if velocity_clip > 0:
            vel = np.clip(vel, -velocity_clip, velocity_clip)

        obs[..., 0:2] = pos_smooth
        obs[..., 2:4] = vel

        all_obs.append(obs)
        all_true.append(true_states)
        all_edges.append(true_edges_all[offset : offset + b])

        offset += b

    obs_states = np.concatenate(all_obs, axis=0)
    true_states = np.concatenate(all_true, axis=0)
    edges = np.concatenate(all_edges, axis=0)

    np.savez_compressed(
        out_path,
        obs_states=obs_states,
        true_states=true_states,
        edges=edges,
    )

    print(f"[saved] {out_path} obs={obs_states.shape} true={true_states.shape} edges={edges.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    scfg = cfg["savi"]

    device = get_device(scfg.get("device", "auto"))
    print(f"[device] {device}")

    model = SAViHintedSlotEncoder(
        num_objects=int(cfg["data"]["num_objects"]),
        crop_size=int(scfg.get("crop_size", 16)),
        hidden_dim=int(scfg.get("hidden_dim", 128)),
        slot_dim=int(scfg.get("slot_dim", 128)),
    ).to(device)

    ckpt_path = Path(args.checkpoint or Path(scfg["checkpoint_dir"]) / "savi_hinted_best.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"[loaded] {ckpt_path}")

    rendered_dir = Path(cfg["data"]["rendered_dir"])
    out_dir = Path(cfg["data"]["out_dir"])
    ensure_dir(str(out_dir))

    for split in ["train", "val", "test"]:
        export_split(
            model=model,
            split_path=rendered_dir / f"{split}.npz",
            out_path=out_dir / f"{split}.npz",
            device=device,
            cfg=cfg,
        )

    print("[done] exported SAVi-hinted states")


if __name__ == "__main__":
    main()
