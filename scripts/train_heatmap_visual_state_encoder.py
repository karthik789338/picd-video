#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.rendered_video_dataset import RenderedFrameDataset
from src.models.heatmap_state_encoder import HeatmapObjectStateEncoder
from src.training.train_utils import AverageMeter, get_device, to_device
from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def heatmap_entropy(probs: torch.Tensor) -> torch.Tensor:
    """
    probs: [B, N, H*W]
    Lower entropy encourages sharper localization maps.
    """
    eps = 1e-8
    entropy = -(probs * torch.log(probs + eps)).sum(dim=-1)
    entropy = entropy / torch.log(torch.tensor(probs.shape[-1], device=probs.device, dtype=probs.dtype))
    return entropy.mean()


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    radius_loss_weight: float,
    entropy_loss_weight: float,
    grad_clip: float | None,
    train: bool,
):
    model.train(train)

    total_meter = AverageMeter()
    pos_meter = AverageMeter()
    radius_meter = AverageMeter()
    entropy_meter = AverageMeter()

    for batch in tqdm(loader, leave=False):
        batch = to_device(batch, device)

        frames = batch["frame"]
        target = batch["target"]

        with torch.set_grad_enabled(train):
            out = model(frames)
            pred = out["state"]

            pos_loss = F.mse_loss(pred[..., 0:2], target[..., 0:2])
            radius_loss = F.mse_loss(pred[..., 2:3], target[..., 2:3])
            ent_loss = heatmap_entropy(out["heatmap_probs"])

            loss = (
                pos_loss
                + float(radius_loss_weight) * radius_loss
                + float(entropy_loss_weight) * ent_loss
            )

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        float(grad_clip),
                    )

                optimizer.step()

        bs = frames.shape[0]

        total_meter.update(loss.item(), bs)
        pos_meter.update(pos_loss.item(), bs)
        radius_meter.update(radius_loss.item(), bs)
        entropy_meter.update(ent_loss.item(), bs)

    return {
        "loss": total_meter.avg,
        "pos_loss": pos_meter.avg,
        "radius_loss": radius_meter.avg,
        "entropy_loss": entropy_meter.avg,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    vcfg = cfg["vision"]

    device = get_device(vcfg.get("device", "auto"))
    print(f"[device] {device}")

    rendered_dir = Path(cfg["data"]["rendered_dir"])

    train_ds = RenderedFrameDataset(str(rendered_dir / "train.npz"))
    val_ds = RenderedFrameDataset(str(rendered_dir / "val.npz"))

    train_loader = DataLoader(
        train_ds,
        batch_size=int(vcfg["batch_size"]),
        shuffle=True,
        num_workers=int(vcfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=int(vcfg["batch_size"]),
        shuffle=False,
        num_workers=int(vcfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    model = HeatmapObjectStateEncoder(
        num_objects=int(cfg["data"]["num_objects"]),
        hidden_dim=int(vcfg.get("hidden_dim", 128)),
        temperature=float(vcfg.get("temperature", 0.5)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(vcfg["lr"]),
        weight_decay=float(vcfg.get("weight_decay", 0.0)),
    )

    ckpt_dir = Path(vcfg["checkpoint_dir"])
    ensure_dir(str(ckpt_dir))

    ckpt_path = ckpt_dir / "heatmap_visual_encoder_best.pt"

    best_val = float("inf")

    for epoch in range(1, int(vcfg["epochs"]) + 1):
        print(f"\n[heatmap vision epoch {epoch:03d}/{vcfg['epochs']}]")

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            radius_loss_weight=float(vcfg.get("radius_loss_weight", 0.2)),
            entropy_loss_weight=float(vcfg.get("entropy_loss_weight", 0.001)),
            grad_clip=vcfg.get("grad_clip"),
            train=True,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            device=device,
            radius_loss_weight=float(vcfg.get("radius_loss_weight", 0.2)),
            entropy_loss_weight=float(vcfg.get("entropy_loss_weight", 0.001)),
            grad_clip=None,
            train=False,
        )

        print(
            f"train loss={train_metrics['loss']:.8f} "
            f"pos={train_metrics['pos_loss']:.8f} "
            f"radius={train_metrics['radius_loss']:.8f} "
            f"entropy={train_metrics['entropy_loss']:.8f} | "
            f"val loss={val_metrics['loss']:.8f} "
            f"pos={val_metrics['pos_loss']:.8f} "
            f"radius={val_metrics['radius_loss']:.8f} "
            f"entropy={val_metrics['entropy_loss']:.8f}"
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

    print(f"[done] best heatmap visual encoder: {ckpt_path}")


if __name__ == "__main__":
    main()
