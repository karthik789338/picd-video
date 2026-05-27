#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm

from src.evaluation.metrics import trajectory_metrics, binary_edge_metrics, best_threshold_edge_metrics
from src.models.picd_dynamics import PICDOracleModel
from src.training.train_utils import get_device
from src.utils.config import ensure_dir, load_config


def load_model(cfg, model_name, checkpoint_path, device):
    mcfg = cfg["model"]

    model = PICDOracleModel(
        state_dim=int(mcfg["state_dim"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        edge_hidden_dim=int(mcfg["edge_hidden_dim"]),
        message_dim=int(mcfg["message_dim"]),
        dropout=float(mcfg.get("dropout", 0.0)),
        mode=model_name,
    ).to(device)

    ckpt = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"[loaded] {checkpoint_path}")

    return model


@torch.no_grad()
def rollout_all(model, states, device, steps):
    preds = []
    edge_scores = []

    batch_size = 64

    for start in tqdm(range(0, states.shape[0], batch_size), leave=False):
        batch = torch.from_numpy(states[start : start + batch_size, 0]).float().to(device)

        roll, logits = model.rollout(batch, steps=steps)

        preds.append(roll.cpu().numpy())
        edge_scores.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(preds, axis=0), np.concatenate(edge_scores, axis=0)


def contact_metrics(true_edges, edge_scores, threshold=0.5):
    base = binary_edge_metrics(
        true_edges,
        edge_scores,
        threshold=threshold,
    )

    best = best_threshold_edge_metrics(
        true_edges,
        edge_scores,
    )

    base.update(best)
    return base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", choices=["dynamic", "static", "nograph"], required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--cf_path", default=None)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    device = get_device(cfg["training"].get("device", "auto"))
    print(f"[device] {device}")

    if args.checkpoint is None:
        ckpt_path = Path(cfg["training"]["checkpoint_dir"]) / f"{args.model}_best.pt"
    else:
        ckpt_path = Path(args.checkpoint)

    model = load_model(cfg, args.model, ckpt_path, device)

    if args.cf_path is None:
        cf_path = Path(cfg["data"]["out_dir"]) / "counterfactual_test.npz"
    else:
        cf_path = Path(args.cf_path)

    data = np.load(cf_path)

    cd_states = data["cd_states"].astype(np.float32)
    cd_edges = data["cd_edges"].astype(np.float32)

    steps = min(int(cfg["evaluation"].get("rollout_steps", 39)), cd_states.shape[1] - 1)

    pred_states, pred_edge_scores = rollout_all(
        model=model,
        states=cd_states,
        device=device,
        steps=steps,
    )

    true_states = cd_states[:, : steps + 1]
    true_edges = cd_edges[:, :steps]

    traj = trajectory_metrics(true_states, pred_states)
    graph = contact_metrics(
        true_edges,
        pred_edge_scores,
        threshold=float(cfg["evaluation"].get("edge_threshold", 0.5)),
    )

    metrics = {
        "setting": "cophy_counterfactual_cd",
        "model": args.model,
        "num_sequences": int(cd_states.shape[0]),
        "checkpoint": str(ckpt_path),
        "cf_path": str(cf_path),
        "trajectory": traj,
        "graph": graph,
    }

    if args.output_dir is None:
        out_dir = Path(cfg["evaluation"]["output_dir"]) / "counterfactual"
    else:
        out_dir = Path(args.output_dir)

    ensure_dir(str(out_dir))

    out_path = out_dir / f"eval_cophy_cf_{args.model}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
