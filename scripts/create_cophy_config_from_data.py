#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_config", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--contact_margin", type=float, default=0.12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()

    data = np.load(Path(args.data_dir) / "train.npz")
    states = data["states"]

    seq_len = int(states.shape[1])
    num_objects = int(states.shape[2])

    cfg = {
        "seed": 42,
        "data": {
            "out_dir": args.data_dir,
            "sequence_length": seq_len,
            "num_objects": num_objects,
            "dt": 0.05,
            "box_size": 1.0,
            "contact_margin": args.contact_margin,
        },
        "training": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": 0.00001,
            "edge_loss_weight": 0.5,
            "sparse_loss_weight": 0.0005,
            "edge_pos_weight": 0.0,
            "edge_focal_gamma": 0.0,
            "grad_clip": 1.0,
            "device": "auto",
            "num_workers": 0,
            "checkpoint_dir": args.checkpoint_dir,
        },
        "physics": {
            "enabled": True,
            "contact_margin": args.contact_margin,
            "contact_consistency_weight": 0.02,
            "temporal_smoothness_weight": 0.005,
            "momentum_weight": 0.005,
            "energy_weight": 0.002,
            "action_reaction_weight": 0.001,
        },
        "model": {
            "state_dim": 6,
            "hidden_dim": 128,
            "edge_hidden_dim": 128,
            "message_dim": 128,
            "dropout": 0.0,
            "edge_threshold": 0.5,
        },
        "evaluation": {
            "output_dir": args.output_dir,
            "rollout_steps": seq_len - 1,
            "edge_threshold": 0.5,
        },
    }

    out_path = Path(args.out_config)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"[saved] {out_path}")
    print(f"sequence_length={seq_len} num_objects={num_objects} rollout_steps={seq_len - 1}")


if __name__ == "__main__":
    main()
