#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.data.synthetic_physics import SimConfig, generate_dataset
from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def build_sim_config(data_cfg: dict) -> SimConfig:
    valid = {
        field.name
        for field in SimConfig.__dataclass_fields__.values()
    }

    return SimConfig(
        **{
            k: v
            for k, v in data_cfg.items()
            if k in valid
        }
    )


def save_split(
    out_dir: Path,
    name: str,
    states: np.ndarray,
    edges: np.ndarray,
) -> None:
    path = out_dir / f"{name}.npz"

    np.savez_compressed(
        path,
        states=states,
        edges=edges,
    )

    print(f"[saved] {path} states={states.shape} edges={edges.shape}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    data_cfg = cfg["data"]
    out_dir = Path(data_cfg["out_dir"])
    ensure_dir(str(out_dir))

    sim_cfg = build_sim_config(data_cfg)

    split_specs = [
        ("train", int(data_cfg["num_train"]), cfg.get("seed", 42) + 11),
        ("val", int(data_cfg["num_val"]), cfg.get("seed", 42) + 22),
        ("test", int(data_cfg["num_test"]), cfg.get("seed", 42) + 33),
    ]

    for split, count, seed in split_specs:
        print(f"[generate] split={split} count={count}")

        states, edges = generate_dataset(
            num_sequences=count,
            cfg=sim_cfg,
            seed=seed,
        )

        save_split(out_dir, split, states, edges)

    print("[done] synthetic oracle dataset ready")


if __name__ == "__main__":
    main()
