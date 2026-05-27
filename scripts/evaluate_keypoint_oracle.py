#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.noisy_dataset import NoisyOracleStateDataset
from src.evaluation.metrics import (
    binary_edge_metrics,
    best_threshold_edge_metrics,
    physical_consistency_metrics,
    trajectory_metrics,
)
from src.models.picd_dynamics import PICDOracleModel
from src.training.train_utils import get_device, to_device
from src.utils.config import ensure_dir, load_config


@torch.no_grad()
def collect_predictions(
    model,
    loader,
    device,
    rollout_steps: int,
):
    model.eval()

    all_true_states = []
    all_roll_states = []
    all_true_edges = []
    all_edge_scores = []
    all_one_step_pred = []
    all_one_step_true = []

    for batch in tqdm(loader, leave=False):
        batch = to_device(batch, device)

        obs_states = batch["obs_states"]
        true_states = batch["true_states"]
        edges = batch["edges"]

        outputs = model.forward_sequence(obs_states)

        one_step_pred = outputs["pred_next"]

        roll_states, roll_logits = model.rollout(
            obs_states[:, 0],
            steps=rollout_steps,
        )

        roll_scores = torch.sigmoid(roll_logits)

        all_true_states.append(true_states[:, : rollout_steps + 1].cpu().numpy())
        all_roll_states.append(roll_states.cpu().numpy())
        all_true_edges.append(edges[:, :rollout_steps].cpu().numpy())
        all_edge_scores.append(roll_scores.cpu().numpy())

        all_one_step_true.append(true_states[:, 1:].cpu().numpy())
        all_one_step_pred.append(one_step_pred.cpu().numpy())

    return {
        "true_states": np.concatenate(all_true_states, axis=0),
        "roll_states": np.concatenate(all_roll_states, axis=0),
        "true_edges": np.concatenate(all_true_edges, axis=0),
        "edge_scores": np.concatenate(all_edge_scores, axis=0),
        "one_step_true": np.concatenate(all_one_step_true, axis=0),
        "one_step_pred": np.concatenate(all_one_step_pred, axis=0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--model",
        choices=["dynamic", "static", "nograph"],
        default="dynamic",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", default=None)

    args = parser.parse_args()

    cfg = load_config(args.config)

    device = get_device(cfg["training"].get("device", "auto"))
    print(f"[device] {device}")

    data_dir = Path(cfg["data"]["out_dir"])

    ds = NoisyOracleStateDataset(str(data_dir / f"{args.split}.npz"))

    loader = DataLoader(
        ds,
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

    if args.checkpoint is None:
        ckpt_path = Path(cfg["training"]["checkpoint_dir"]) / f"{args.model}_best.pt"
    else:
        ckpt_path = Path(args.checkpoint)

    ckpt = torch.load(
        ckpt_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(ckpt["model_state"])

    print(f"[loaded] {ckpt_path}")

    rollout_steps = int(
        cfg["evaluation"].get(
            "rollout_steps",
            cfg["data"]["sequence_length"] - 1,
        )
    )

    rollout_steps = min(
        rollout_steps,
        int(cfg["data"]["sequence_length"]) - 1,
    )

    pred = collect_predictions(
        model=model,
        loader=loader,
        device=device,
        rollout_steps=rollout_steps,
    )

    one_step = trajectory_metrics(
        pred["one_step_true"],
        pred["one_step_pred"],
    )

    rollout = trajectory_metrics(
        pred["true_states"],
        pred["roll_states"],
    )

    edge_metrics = binary_edge_metrics(
        pred["true_edges"],
        pred["edge_scores"],
        threshold=float(cfg["evaluation"].get("edge_threshold", 0.5)),
    )

    best_edge_metrics = best_threshold_edge_metrics(
        pred["true_edges"],
        pred["edge_scores"],
    )

    edge_metrics.update(best_edge_metrics)

    physics_metrics = physical_consistency_metrics(
        rollout_states=pred["roll_states"],
        edge_scores=pred["edge_scores"],
        edge_threshold=float(cfg["evaluation"].get("edge_threshold", 0.5)),
        contact_margin=float(cfg.get("physics", {}).get("contact_margin", 0.02)),
    )

    metrics = {
        "model": args.model,
        "split": args.split,
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_val_loss": float(ckpt.get("val_loss", float("nan"))),
        "input_type": "noisy_keypoint_states",
        "one_step": one_step,
        "rollout": rollout,
        "graph": edge_metrics,
        "physics": physics_metrics,
    }

    out_dir = Path(cfg["evaluation"]["output_dir"])
    ensure_dir(str(out_dir))

    out_path = out_dir / f"eval_keypoint_{args.model}_{args.split}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
