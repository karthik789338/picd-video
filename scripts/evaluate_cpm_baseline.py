#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.evaluation.metrics import trajectory_metrics
from src.models.cpm_baseline import CPMStyleGRUDynamics
from src.training.train_utils import get_device
from src.utils.config import ensure_dir, load_config


class EvalStateDataset(Dataset):
    def __init__(self, path: str, prefer_obs: bool = False):
        data = np.load(Path(path))

        if prefer_obs and "obs_states" in data:
            input_states = data["obs_states"].astype(np.float32)
        elif "states" in data:
            input_states = data["states"].astype(np.float32)
        elif "obs_states" in data:
            input_states = data["obs_states"].astype(np.float32)
        else:
            raise ValueError(f"No states or obs_states found in {path}")

        if "true_states" in data:
            target_states = data["true_states"].astype(np.float32)
        elif "states" in data:
            target_states = data["states"].astype(np.float32)
        else:
            target_states = input_states.copy()

        self.input_states = torch.from_numpy(input_states).float()
        self.target_states = torch.from_numpy(target_states).float()

    def __len__(self):
        return self.input_states.shape[0]

    def __getitem__(self, idx):
        return {
            "input_states": self.input_states[idx],
            "target_states": self.target_states[idx],
        }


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
def evaluate(model, loader, device, context_len: int, rollout_steps: int):
    all_true = []
    all_pred = []
    all_one_true = []
    all_one_pred = []

    for batch in tqdm(loader, leave=False):
        inp = batch["input_states"].to(device)
        target = batch["target_states"].to(device)

        one_pred = model.teacher_force(inp, context_len=context_len)
        one_true = target[:, context_len:]

        max_steps = min(
            rollout_steps,
            inp.shape[1] - context_len,
        )

        context = inp[:, :context_len]
        roll = model.rollout(context, steps=max_steps)

        true_roll = target[:, context_len - 1: context_len - 1 + max_steps + 1]

        all_one_pred.append(one_pred.cpu().numpy())
        all_one_true.append(one_true.cpu().numpy())
        all_pred.append(roll.cpu().numpy())
        all_true.append(true_roll.cpu().numpy())

    one_pred = np.concatenate(all_one_pred, axis=0)
    one_true = np.concatenate(all_one_true, axis=0)

    pred = np.concatenate(all_pred, axis=0)
    true = np.concatenate(all_true, axis=0)

    return {
        "one_step": trajectory_metrics(one_true, one_pred),
        "rollout": trajectory_metrics(true, pred),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prefer_obs", action="store_true")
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

    data_path = Path(cfg["data"]["out_dir"]) / f"{args.split}.npz"

    ds = EvalStateDataset(
        str(data_path),
        prefer_obs=args.prefer_obs,
    )

    loader = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    metrics = evaluate(
        model=model,
        loader=loader,
        device=device,
        context_len=context_len,
        rollout_steps=rollout_steps,
    )

    metrics.update(
        {
            "setting": "cpm_baseline",
            "model": "cpm_gru",
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "context_len": context_len,
            "graph": {
                "note": "CPM baseline has no explicit pairwise graph output."
            },
        }
    )

    out_dir = Path(args.output_dir)
    ensure_dir(str(out_dir))

    out_path = out_dir / f"eval_cpm_{args.split}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
