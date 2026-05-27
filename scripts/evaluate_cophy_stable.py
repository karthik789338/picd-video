#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.evaluation.metrics import (
    trajectory_metrics,
    binary_edge_metrics,
    best_threshold_edge_metrics,
)
from src.models.picd_dynamics import PICDOracleModel
from src.training.train_utils import get_device, to_device
from src.utils.config import ensure_dir, load_config


class CophyDataset(Dataset):
    def __init__(self, path: str):
        data = np.load(path)
        self.states = torch.from_numpy(data["states"]).float()
        self.edges = torch.from_numpy(data["edges"]).float()

    def __len__(self):
        return self.states.shape[0]

    def __getitem__(self, idx):
        return {
            "states": self.states[idx],
            "edges": self.edges[idx],
        }


def clamp_state(
    x: torch.Tensor,
    pos_min: float,
    pos_max: float,
    vel_min: float,
    vel_max: float,
    radius_min: float,
    radius_max: float,
) -> torch.Tensor:
    y = x.clone()

    y[..., 0:2] = torch.clamp(y[..., 0:2], pos_min, pos_max)
    y[..., 2:4] = torch.clamp(y[..., 2:4], vel_min, vel_max)

    # Keep masses positive and bounded.
    y[..., 4] = torch.clamp(y[..., 4], 0.1, 10.0)

    # Keep radii physically sane.
    y[..., 5] = torch.clamp(y[..., 5], radius_min, radius_max)

    return y


@torch.no_grad()
def stable_rollout(
    model,
    init_state: torch.Tensor,
    steps: int,
    pos_min: float,
    pos_max: float,
    vel_min: float,
    vel_max: float,
    radius_min: float,
    radius_max: float,
):
    cur = clamp_state(
        init_state,
        pos_min=pos_min,
        pos_max=pos_max,
        vel_min=vel_min,
        vel_max=vel_max,
        radius_min=radius_min,
        radius_max=radius_max,
    )

    static_ref = cur if model.mode == "static" else None

    states = [cur]
    logits_all = []

    for _ in range(steps):
        logits = model.infer_edges(cur, static_ref=static_ref)
        adj_prob = torch.sigmoid(logits) if model.mode != "nograph" else None

        nxt = model.dynamics(cur, adj_prob)

        nxt = clamp_state(
            nxt,
            pos_min=pos_min,
            pos_max=pos_max,
            vel_min=vel_min,
            vel_max=vel_max,
            radius_min=radius_min,
            radius_max=radius_max,
        )

        states.append(nxt)
        logits_all.append(logits)

        cur = nxt

    return torch.stack(states, dim=1), torch.stack(logits_all, dim=1)


def load_model(cfg, model_name, ckpt_path, device):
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
        ckpt_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"[loaded] {ckpt_path}")

    return model


@torch.no_grad()
def evaluate_ab(
    model,
    loader,
    device,
    rollout_steps,
    clamp_cfg,
):
    all_true_states = []
    all_pred_states = []
    all_true_edges = []
    all_edge_scores = []

    for batch in tqdm(loader, leave=False):
        batch = to_device(batch, device)

        states = batch["states"]
        edges = batch["edges"]

        pred_states, pred_logits = stable_rollout(
            model=model,
            init_state=states[:, 0],
            steps=rollout_steps,
            **clamp_cfg,
        )

        all_true_states.append(states[:, : rollout_steps + 1].cpu().numpy())
        all_pred_states.append(pred_states.cpu().numpy())
        all_true_edges.append(edges[:, :rollout_steps].cpu().numpy())
        all_edge_scores.append(torch.sigmoid(pred_logits).cpu().numpy())

    true_states = np.concatenate(all_true_states, axis=0)
    pred_states = np.concatenate(all_pred_states, axis=0)
    true_edges = np.concatenate(all_true_edges, axis=0)
    edge_scores = np.concatenate(all_edge_scores, axis=0)

    traj = trajectory_metrics(true_states, pred_states)

    graph = binary_edge_metrics(
        true_edges,
        edge_scores,
        threshold=0.5,
    )

    graph.update(
        best_threshold_edge_metrics(
            true_edges,
            edge_scores,
        )
    )

    return traj, graph


@torch.no_grad()
def evaluate_cd_counterfactual(
    model,
    cf_path: Path,
    device,
    rollout_steps,
    clamp_cfg,
):
    data = np.load(cf_path)

    cd_states = data["cd_states"].astype(np.float32)
    cd_edges = data["cd_edges"].astype(np.float32)

    all_pred_states = []
    all_edge_scores = []

    batch_size = 64

    for start in tqdm(range(0, cd_states.shape[0], batch_size), leave=False):
        batch = torch.from_numpy(cd_states[start : start + batch_size, 0]).float().to(device)

        pred_states, pred_logits = stable_rollout(
            model=model,
            init_state=batch,
            steps=rollout_steps,
            **clamp_cfg,
        )

        all_pred_states.append(pred_states.cpu().numpy())
        all_edge_scores.append(torch.sigmoid(pred_logits).cpu().numpy())

    pred_states = np.concatenate(all_pred_states, axis=0)
    edge_scores = np.concatenate(all_edge_scores, axis=0)

    true_states = cd_states[:, : rollout_steps + 1]
    true_edges = cd_edges[:, :rollout_steps]

    traj = trajectory_metrics(true_states, pred_states)

    graph = binary_edge_metrics(
        true_edges,
        edge_scores,
        threshold=0.5,
    )

    graph.update(
        best_threshold_edge_metrics(
            true_edges,
            edge_scores,
        )
    )

    return traj, graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", choices=["dynamic", "static", "nograph"], required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", choices=["ab", "cd"], default="ab")
    parser.add_argument("--pos_min", type=float, default=0.0)
    parser.add_argument("--pos_max", type=float, default=1.0)
    parser.add_argument("--vel_min", type=float, default=-0.15)
    parser.add_argument("--vel_max", type=float, default=0.15)
    parser.add_argument("--radius_min", type=float, default=0.01)
    parser.add_argument("--radius_max", type=float, default=0.08)
    args = parser.parse_args()

    cfg = load_config(args.config)

    device = get_device(cfg["training"].get("device", "auto"))
    print(f"[device] {device}")

    if args.checkpoint is None:
        ckpt_path = Path(cfg["training"]["checkpoint_dir"]) / f"{args.model}_best.pt"
    else:
        ckpt_path = Path(args.checkpoint)

    model = load_model(cfg, args.model, ckpt_path, device)

    rollout_steps = int(cfg["evaluation"].get("rollout_steps", cfg["data"]["sequence_length"] - 1))
    rollout_steps = min(rollout_steps, int(cfg["data"]["sequence_length"]) - 1)

    clamp_cfg = {
        "pos_min": args.pos_min,
        "pos_max": args.pos_max,
        "vel_min": args.vel_min,
        "vel_max": args.vel_max,
        "radius_min": args.radius_min,
        "radius_max": args.radius_max,
    }

    if args.mode == "ab":
        data_path = Path(cfg["data"]["out_dir"]) / f"{args.split}.npz"
        ds = CophyDataset(str(data_path))

        loader = DataLoader(
            ds,
            batch_size=int(cfg["training"]["batch_size"]),
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

        traj, graph = evaluate_ab(
            model=model,
            loader=loader,
            device=device,
            rollout_steps=rollout_steps,
            clamp_cfg=clamp_cfg,
        )

        out_dir = Path(cfg["evaluation"]["output_dir"]) / "stable"
        out_name = f"eval_cophy_stable_ab_{args.model}.json"

    else:
        cf_path = Path(cfg["data"]["out_dir"]) / "counterfactual_test.npz"

        traj, graph = evaluate_cd_counterfactual(
            model=model,
            cf_path=cf_path,
            device=device,
            rollout_steps=rollout_steps,
            clamp_cfg=clamp_cfg,
        )

        out_dir = Path(cfg["evaluation"]["output_dir"]) / "stable"
        out_name = f"eval_cophy_stable_cd_{args.model}.json"

    ensure_dir(str(out_dir))

    metrics = {
        "setting": f"cophy_stable_{args.mode}",
        "model": args.model,
        "trajectory": traj,
        "graph": graph,
        "clamp": clamp_cfg,
    }

    out_path = out_dir / out_name

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
