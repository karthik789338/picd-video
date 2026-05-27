#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.savi_video_dataset import SAViRenderedVideoDataset
from src.models.savi_hinted_v2_encoder import SAViHintedV2Encoder
from src.training.train_utils import AverageMeter, get_device, to_device
from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def entropy_loss(probs: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    ent = -(probs * torch.log(probs + eps)).sum(dim=-1)
    ent = ent / torch.log(torch.tensor(probs.shape[-1], device=probs.device, dtype=probs.dtype))
    return ent.mean()


def smoothness_loss(pred: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] < 3:
        return torch.zeros((), device=pred.device)

    vel = pred[:, 1:, :, 0:2] - pred[:, :-1, :, 0:2]
    acc = vel[:, 1:] - vel[:, :-1]

    return torch.mean(acc ** 2)


def run_epoch(model, loader, optimizer, device, cfg, train: bool):
    model.train(train)

    scfg = cfg["savi"]

    total_meter = AverageMeter()
    pos_meter = AverageMeter()
    radius_meter = AverageMeter()
    entropy_meter = AverageMeter()
    smooth_meter = AverageMeter()

    for batch in tqdm(loader, leave=False):
        batch = to_device(batch, device)

        video = batch["video"]
        target = batch["target"]
        hints = batch["hints"]

        with torch.set_grad_enabled(train):
            out = model(video, hints)
            pred = out["states"]

            pos_loss = F.mse_loss(pred[..., 0:2], target[..., 0:2])
            radius_loss = F.mse_loss(pred[..., 2:3], target[..., 2:3])
            ent_loss = entropy_loss(out["heatmap_probs"])
            sm_loss = smoothness_loss(pred)

            loss = (
                pos_loss
                + float(scfg.get("radius_loss_weight", 0.2)) * radius_loss
                + float(scfg.get("entropy_loss_weight", 0.001)) * ent_loss
                + float(scfg.get("smoothness_weight", 0.02)) * sm_loss
            )

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                grad_clip = scfg.get("grad_clip")
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))

                optimizer.step()

        bs = video.shape[0]

        total_meter.update(loss.item(), bs)
        pos_meter.update(pos_loss.item(), bs)
        radius_meter.update(radius_loss.item(), bs)
        entropy_meter.update(ent_loss.item(), bs)
        smooth_meter.update(sm_loss.item(), bs)

    return {
        "loss": total_meter.avg,
        "pos_loss": pos_meter.avg,
        "radius_loss": radius_meter.avg,
        "entropy_loss": entropy_meter.avg,
        "smoothness_loss": smooth_meter.avg,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    scfg = cfg["savi"]

    device = get_device(scfg.get("device", "auto"))
    print(f"[device] {device}")

    rendered_dir = Path(cfg["data"]["rendered_dir"])

    train_ds = SAViRenderedVideoDataset(
        str(rendered_dir / "train.npz"),
        hint_noise_std=float(scfg.get("hint_noise_std", 0.0)),
    )

    val_ds = SAViRenderedVideoDataset(
        str(rendered_dir / "val.npz"),
        hint_noise_std=0.0,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(scfg["batch_size"]),
        shuffle=True,
        num_workers=int(scfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=int(scfg["batch_size"]),
        shuffle=False,
        num_workers=int(scfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    model = SAViHintedV2Encoder(
        num_objects=int(cfg["data"]["num_objects"]),
        hidden_dim=int(scfg.get("hidden_dim", 128)),
        slot_dim=int(scfg.get("slot_dim", 128)),
        temperature=float(scfg.get("temperature", 0.25)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(scfg["lr"]),
        weight_decay=float(scfg.get("weight_decay", 0.0)),
    )

    ckpt_dir = Path(scfg["checkpoint_dir"])
    ensure_dir(str(ckpt_dir))
    ckpt_path = ckpt_dir / "savi_hinted_v2_best.pt"

    best_val = float("inf")

    for epoch in range(1, int(scfg["epochs"]) + 1):
        print(f"\n[savi-v2 epoch {epoch:03d}/{scfg['epochs']}]")

        train_metrics = run_epoch(model, train_loader, optimizer, device, cfg, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, cfg, train=False)

        print(
            f"train loss={train_metrics['loss']:.8f} "
            f"pos={train_metrics['pos_loss']:.8f} "
            f"radius={train_metrics['radius_loss']:.8f} "
            f"ent={train_metrics['entropy_loss']:.8f} "
            f"smooth={train_metrics['smoothness_loss']:.8f} | "
            f"val loss={val_metrics['loss']:.8f} "
            f"pos={val_metrics['pos_loss']:.8f} "
            f"radius={val_metrics['radius_loss']:.8f} "
            f"ent={val_metrics['entropy_loss']:.8f} "
            f"smooth={val_metrics['smoothness_loss']:.8f}"
        )

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_loss": best_val,
                },
                ckpt_path,
            )
            print(f"[saved] {ckpt_path} val_loss={best_val:.8f}")

    print(f"[done] best checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
