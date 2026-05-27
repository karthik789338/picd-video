#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.data.noisy_dataset import NoisyOracleStateDataset
from src.models.picd_dynamics import PICDOracleModel
from src.training.train_utils import get_device
from src.utils.config import ensure_dir, load_config


def load_cf_helpers():
    helper_path = Path("scripts/evaluate_counterfactual.py")
    spec = importlib.util.spec_from_file_location("cf_helpers", helper_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_model(
    cfg: dict,
    model_name: str,
    checkpoint_path: Path,
    device: torch.device,
) -> PICDOracleModel:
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


def evaluate_keypoint_intervention(
    model,
    dataset,
    cfg,
    device,
    helpers,
    intervention: str,
    num_samples: int,
    velocity_scale: float,
    mass_factor: float,
):
    data_cfg = cfg["data"]

    steps = int(cfg["evaluation"].get("rollout_steps", data_cfg["sequence_length"] - 1))
    steps = min(steps, int(data_cfg["sequence_length"]) - 1)

    dt = float(data_cfg["dt"])
    box_size = float(data_cfg["box_size"])

    contact_margin = float(
        cfg.get("physics", {}).get(
            "contact_margin",
            data_cfg.get("contact_margin", 0.005),
        )
    )

    total = min(num_samples, len(dataset))

    true_all = []
    pred_all = []
    active_all = []

    for idx in tqdm(range(total), desc=f"keypoint-cf-{intervention}", leave=False):
        sample = dataset[idx]

        true_init_np = sample["true_states"][0].numpy().astype(np.float32)
        obs_init_np = sample["obs_states"][0].numpy().astype(np.float32)

        n = true_init_np.shape[0]
        target_idx = idx % n

        true_states, _, active = helpers.simulate_ground_truth_counterfactual(
            init_state=true_init_np,
            steps=steps,
            dt=dt,
            box_size=box_size,
            contact_margin=contact_margin,
            intervention=intervention,
            target_idx=target_idx,
            velocity_scale=velocity_scale,
            mass_factor=mass_factor,
        )

        obs_init_torch = torch.from_numpy(obs_init_np).float().unsqueeze(0).to(device)

        pred_states, _ = helpers.model_counterfactual_rollout(
            model=model,
            init_state=obs_init_torch,
            steps=steps,
            intervention=intervention,
            target_idx=target_idx,
            velocity_scale=velocity_scale,
            mass_factor=mass_factor,
        )

        true_all.append(true_states)
        pred_all.append(pred_states)
        active_all.append(active)

    true_all = np.stack(true_all, axis=0)
    pred_all = np.stack(pred_all, axis=0)
    active_all = np.stack(active_all, axis=0)

    traj = helpers.active_trajectory_metrics(
        true_states=true_all,
        pred_states=pred_all,
        active_masks=active_all,
    )

    contacts = helpers.active_contact_metrics(
        true_states=true_all,
        pred_states=pred_all,
        active_masks=active_all,
        contact_margin=contact_margin,
    )

    return {
        **traj,
        **contacts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--model",
        choices=["dynamic", "static", "nograph"],
        required=True,
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num_samples", type=int, default=300)
    parser.add_argument("--interventions", default="velocity,mass,remove")
    parser.add_argument("--velocity_scale", type=float, default=1.5)
    parser.add_argument("--mass_factor", type=float, default=2.0)
    parser.add_argument("--output_dir", default="outputs_phase4b_keypoint_counterfactual")
    args = parser.parse_args()

    cfg = load_config(args.config)

    helpers = load_cf_helpers()

    device = get_device(cfg["training"].get("device", "auto"))
    print(f"[device] {device}")

    if args.checkpoint is None:
        checkpoint = Path(cfg["training"]["checkpoint_dir"]) / f"{args.model}_best.pt"
    else:
        checkpoint = Path(args.checkpoint)

    dataset = NoisyOracleStateDataset(
        str(Path(cfg["data"]["out_dir"]) / f"{args.split}.npz")
    )

    model = load_model(
        cfg=cfg,
        model_name=args.model,
        checkpoint_path=checkpoint,
        device=device,
    )

    interventions = [
        x.strip()
        for x in args.interventions.split(",")
        if x.strip()
    ]

    results = {
        "model": args.model,
        "split": args.split,
        "input_type": "smoothed_noisy_keypoint_states",
        "checkpoint": str(checkpoint),
        "num_samples": min(args.num_samples, len(dataset)),
        "velocity_scale": args.velocity_scale,
        "mass_factor": args.mass_factor,
        "interventions": {},
    }

    for intervention in interventions:
        metrics = evaluate_keypoint_intervention(
            model=model,
            dataset=dataset,
            cfg=cfg,
            device=device,
            helpers=helpers,
            intervention=intervention,
            num_samples=args.num_samples,
            velocity_scale=args.velocity_scale,
            mass_factor=args.mass_factor,
        )

        results["interventions"][intervention] = metrics

    out_dir = Path(args.output_dir)
    ensure_dir(str(out_dir))

    out_path = out_dir / f"counterfactual_keypoint_{args.model}_{args.split}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
