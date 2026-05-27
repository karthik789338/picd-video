#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.cpm_baseline import CPMStyleGRUDynamics
from src.training.train_utils import get_device
from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


class StateSequenceDataset(Dataset):
    def __init__(self, path: str, prefer_obs: bool = False):
        data = np.load(Path(path))

        if prefer_obs and "obs_states" in data:
            states = data["obs_states"]
        elif "states" in data:
            states = data["states"]
        elif "obs_states" in data:
            states = data["obs_states"]
        else:
            raise ValueError(f"No states or obs_states found in {path}")

        self.states = torch.from_numpy(states.astype(np.float32)).float()

    def __len__(self):
        return self.states.shape[0]

    def __getitem__(self, idx):
        return {
            "states": self.states[idx],
        }


class AverageMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n):
        self.total += float(value) * int(n)
        self.count += int(n)

    @property
    def avg(self):
        return self.total / max(self.count, 1)


def make_model(cfg, args, device):
    data_cfg = cfg["data"]

    model = CPMStyleGRUDynamics(
        num_objects=int(data_cfg["num_objects"]),
        state_dim=int(cfg.get("model", {}).get("state_dim", 6)),
        hidden_dim=int(args.hidden_dim),
        context_layers=int(args.context_layers),
        dropout=float(args.dropout),
        state_delta_scale=float(args.state_delta_scale),
        copy_static_attrs=not args.predict_static_attrs,
        vel_min=-float(args.vel_clip),
        vel_max=float(args.vel_clip),
        radius_min=float(args.radius_min),
        radius_max=float(args.radius_max),
    ).to(device)

    return model


def run_epoch(model, loader, optimizer, device, args, train: bool):
    model.train(train)

    total_meter = AverageMeter()
    pos_meter = AverageMeter()
    vel_meter = AverageMeter()
    attr_meter = AverageMeter()

    for batch in tqdm(loader, leave=False):
        states = batch["states"].to(device)

        with torch.set_grad_enabled(train):
            pred = model.teacher_force(
                states,
                context_len=int(args.context_len),
            )

            target = states[:, int(args.context_len):]

            pos_loss = F.mse_loss(pred[..., 0:2], target[..., 0:2])
            vel_loss = F.mse_loss(pred[..., 2:4], target[..., 2:4])
            attr_loss = F.mse_loss(pred[..., 4:6], target[..., 4:6])

            loss = (
                pos_loss
                + float(args.vel_loss_weight) * vel_loss
                + float(args.attr_loss_weight) * attr_loss
            )

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                if args.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        float(args.grad_clip),
                    )

                optimizer.step()

        bs = states.shape[0]

        total_meter.update(loss.item(), bs)
        pos_meter.update(pos_loss.item(), bs)
        vel_meter.update(vel_loss.item(), bs)
        attr_meter.update(attr_loss.item(), bs)

    return {
        "loss": total_meter.avg,
        "pos_loss": pos_meter.avg,
        "vel_loss": vel_meter.avg,
        "attr_loss": attr_meter.avg,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--prefer_obs", action="store_true")

    parser.add_argument("--context_len", type=int, default=1)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--context_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--state_delta_scale", type=float, default=0.25)

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--weight_decay", type=float, default=0.00001)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--vel_clip", type=float, default=1.0)
    parser.add_argument("--radius_min", type=float, default=0.005)
    parser.add_argument("--radius_max", type=float, default=0.15)
    parser.add_argument("--vel_loss_weight", type=float, default=0.5)
    parser.add_argument("--attr_loss_weight", type=float, default=0.05)
    parser.add_argument("--predict_static_attrs", action="store_true")

    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    device = get_device(cfg.get("training", {}).get("device", "auto"))
    print(f"[device] {device}")

    data_dir = Path(cfg["data"]["out_dir"])

    train_ds = StateSequenceDataset(
        str(data_dir / "train.npz"),
        prefer_obs=args.prefer_obs,
    )

    val_ds = StateSequenceDataset(
        str(data_dir / "val.npz"),
        prefer_obs=args.prefer_obs,
    )

    batch_size = int(args.batch_size or cfg.get("training", {}).get("batch_size", 64))
    epochs = int(args.epochs or cfg.get("training", {}).get("epochs", 60))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    model = make_model(cfg, args, device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ensure_dir(str(ckpt_dir))

    best_path = ckpt_dir / "cpm_best.pt"
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        print(f"\n[cpm epoch {epoch:03d}/{epochs}]")

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args,
            train=True,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            args,
            train=False,
        )

        print(
            f"train loss={train_metrics['loss']:.8f} "
            f"pos={train_metrics['pos_loss']:.8f} "
            f"vel={train_metrics['vel_loss']:.8f} | "
            f"val loss={val_metrics['loss']:.8f} "
            f"pos={val_metrics['pos_loss']:.8f} "
            f"vel={val_metrics['vel_loss']:.8f}"
        )

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "args": vars(args),
                    "epoch": epoch,
                    "val_loss": best_val,
                },
                best_path,
            )

            print(f"[saved] {best_path} val_loss={best_val:.8f}")

    print(f"[done] best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
