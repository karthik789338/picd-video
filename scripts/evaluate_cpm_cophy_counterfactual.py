#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.metrics import trajectory_metrics
from src.models.cpm_baseline import CPMStyleGRUDynamics
from src.training.train_utils import get_device
from src.utils.config import ensure_dir, load_config


def build_model_from_ckpt(ckpt, cfg, device):
    args = ckpt["args"]

    model = CPMStyleGRUDynamics(
        num_objects=int(cfg["data"]["num_objects"]),
        state_dim=int(cfg.get("model", {}).get("state_dim", 6)),
        hidden_dim=int(args.get("hidden_dim", 256)),
        context_layers=int(args.get("context_layers", 1)),
        dropout=float(args.get("dropout", 0.0)),
        state_delta_scale=float(args.get("state_delta_scale", 0.25)),
        copy_static_attrs=not bool(args.get("predict_static_attrs", False)),
        vel_min=-float(args.get("vel_clip", 1.0)),
        vel_max=float(args.get("vel_clip", 1.0)),
        radius_min=float(args.get("radius_min", 0.005)),
        radius_max=float(args.get("radius_max", 0.15)),
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return model, args


@torch.no_grad()
def evaluate_cd(model, cd_states, device, context_len, rollout_steps, batch_size):
    all_pred = []
    all_true = []

    steps = min(rollout_steps, cd_states.shape[1] - context_len)

    for start in tqdm(range(0, cd_states.shape[0], batch_size), leave=False):
        batch = torch.from_numpy(cd_states[start:start + batch_size]).float().to(device)

        context = batch[:, :context_len]
        roll = model.rollout(context, steps=steps)

        true = batch[:, context_len - 1: context_len - 1 + steps + 1]

        all_pred.append(roll.cpu().numpy())
        all_true.append(true.cpu().numpy())

    pred = np.concatenate(all_pred, axis=0)
    true = np.concatenate(all_true, axis=0)

    return trajectory_metrics(true, pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cf_path", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    cfg = load_config(args.config)

    device = get_device(cfg.get("training", {}).get("device", "auto"))
    print(f"[device] {device}")

    ckpt = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    model, train_args = build_model_from_ckpt(ckpt, cfg, device)

    context_len = int(train_args.get("context_len", 1))
    rollout_steps = int(cfg.get("evaluation", {}).get("rollout_steps", cfg["data"]["sequence_length"] - 1))

    cf_path = Path(args.cf_path or Path(cfg["data"]["out_dir"]) / "counterfactual_test.npz")
    data = np.load(cf_path)

    cd_states = data["cd_states"].astype(np.float32)

    traj = evaluate_cd(
        model=model,
        cd_states=cd_states,
        device=device,
        context_len=context_len,
        rollout_steps=rollout_steps,
        batch_size=int(args.batch_size),
    )

    metrics = {
        "setting": "cpm_cophy_cd_counterfactual",
        "model": "cpm_gru",
        "checkpoint": str(args.checkpoint),
        "cf_path": str(cf_path),
        "context_len": context_len,
        "trajectory": traj,
        "graph": {
            "note": "CPM baseline has no explicit pairwise graph output."
        },
    }

    out_dir = Path(args.output_dir)
    ensure_dir(str(out_dir))

    out_path = out_dir / "eval_cpm_cophy_cd.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
