#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import OracleStateDataset
from src.losses.oracle_losses import compute_oracle_loss
from src.models.picd_dynamics import PICDOracleModel
from src.training.train_utils import AverageMeter, get_device, to_device
from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    cfg,
    model_mode: str,
    train: bool,
):
    meter = AverageMeter()
    state_meter = AverageMeter()
    edge_meter = AverageMeter()
    physics_meter = AverageMeter()

    model.train(train)

    for batch in tqdm(loader, leave=False):
        batch = to_device(batch, device)

        states = batch["states"]
        edges = batch["edges"]

        with torch.set_grad_enabled(train):
            outputs = model.forward_sequence(states)

            losses = compute_oracle_loss(
                outputs=outputs,
                states=states,
                edges=edges,
                model_mode=model_mode,
                edge_loss_weight=float(cfg["training"]["edge_loss_weight"]),
                sparse_loss_weight=float(cfg["training"]["sparse_loss_weight"]),
                edge_pos_weight=cfg["training"].get("edge_pos_weight"),
                edge_focal_gamma=float(cfg["training"].get("edge_focal_gamma", 0.0)),
                physics_cfg=cfg.get("physics"),
            )

            if train:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()

                grad_clip = cfg["training"].get("grad_clip")

                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        float(grad_clip),
                    )

                optimizer.step()

        bs = states.shape[0]

        meter.update(losses["loss"].item(), bs)
        state_meter.update(losses["state_loss"].item(), bs)
        edge_meter.update(losses["edge_loss"].item(), bs)
        physics_meter.update(losses.get("physics_loss", torch.zeros((), device=device)).item(), bs)

    return {
        "loss": meter.avg,
        "state_loss": state_meter.avg,
        "edge_loss": edge_meter.avg,
        "physics_loss": physics_meter.avg,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--model",
        choices=["dynamic", "static", "nograph"],
        default="dynamic",
    )
    parser.add_argument("--init_checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    device = get_device(cfg["training"].get("device", "auto"))
    print(f"[device] {device}")

    data_dir = Path(cfg["data"]["out_dir"])

    train_ds = OracleStateDataset(str(data_dir / "train.npz"))
    val_ds = OracleStateDataset(str(data_dir / "val.npz"))

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["training"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["training"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    mcfg = cfg["model"]

    model = PICDOracleModel(
        state_dim=int(mcfg["state_dim"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        edge_hidden_dim=int(mcfg["edge_hidden_dim"]),
        message_dim=int(mcfg["message_dim"]),
        dropout=float(mcfg.get("dropout", 0.0)),
        mode=args.model,
    ).to(device)

    if args.init_checkpoint is not None:
        init_path = Path(args.init_checkpoint)
        init_ckpt = torch.load(
            init_path,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(init_ckpt["model_state"])
        print(f"[init loaded] {init_path}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ensure_dir(str(ckpt_dir))

    ckpt_path = ckpt_dir / f"{args.model}_best.pt"

    best_val = float("inf")
    epochs = int(cfg["training"]["epochs"])

    for epoch in range(1, epochs + 1):
        print(f"\n[epoch {epoch:03d}/{epochs}] model={args.model}")

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            cfg=cfg,
            model_mode=args.model,
            train=True,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            device=device,
            cfg=cfg,
            model_mode=args.model,
            train=False,
        )

        print(
            f"train loss={train_metrics['loss']:.6f} "
            f"state={train_metrics['state_loss']:.6f} "
            f"edge={train_metrics['edge_loss']:.6f} "
            f"phys={train_metrics.get('physics_loss', 0.0):.6f} | "
            f"val loss={val_metrics['loss']:.6f} "
            f"state={val_metrics['state_loss']:.6f} "
            f"edge={val_metrics['edge_loss']:.6f} "
            f"phys={val_metrics.get('physics_loss', 0.0):.6f}"
        )

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "model_mode": args.model,
                    "epoch": epoch,
                    "val_loss": best_val,
                },
                ckpt_path,
            )

            print(f"[saved] {ckpt_path} val_loss={best_val:.6f}")

    print(f"[done] best checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
