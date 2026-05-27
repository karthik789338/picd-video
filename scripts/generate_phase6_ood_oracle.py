#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
from copy import deepcopy

import numpy as np
import yaml

from src.data.synthetic_physics import SimConfig, generate_dataset
from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


OOD_VARIANTS = {
    "ood_heavy_mass": {
        "min_mass": 2.0,
        "max_mass": 4.0,
    },
    "ood_light_mass": {
        "min_mass": 0.2,
        "max_mass": 0.5,
    },
    "ood_fast_velocity": {
        "max_speed": 0.9,
    },
    "ood_slow_velocity": {
        "max_speed": 0.25,
    },
    "ood_more_objects": {
        "num_objects": 5,
        "min_initial_distance_factor": 1.2,
    },
    "ood_long_horizon": {
        "sequence_length": 60,
    },
    "ood_large_objects_dense": {
        "min_radius": 0.07,
        "max_radius": 0.095,
        "min_initial_distance_factor": 1.15,
    },
}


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


def write_ood_config(
    base_cfg: dict,
    variant_name: str,
    data_out_dir: str,
    config_out_dir: Path,
) -> Path:
    cfg = deepcopy(base_cfg)

    cfg["data"]["out_dir"] = data_out_dir

    # Use trained Phase 2 oracle checkpoints.
    cfg["training"]["checkpoint_dir"] = "checkpoints_phase2_physics"

    cfg["evaluation"]["output_dir"] = f"outputs_phase6_ood/{variant_name}"

    if variant_name == "ood_long_horizon":
        cfg["evaluation"]["rollout_steps"] = 59
    else:
        cfg["evaluation"]["rollout_steps"] = min(
            int(cfg["data"]["sequence_length"]) - 1,
            39,
        )

    ensure_dir(str(config_out_dir))

    out_path = config_out_dir / f"synthetic_phase6_{variant_name}.yaml"

    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", default="configs/synthetic_phase2_physics.yaml")
    parser.add_argument("--out_root", default="data/processed/phase6_ood")
    parser.add_argument("--config_out_dir", default="configs/phase6_ood")
    parser.add_argument("--num_test", type=int, default=300)
    args = parser.parse_args()

    base_cfg = load_config(args.base_config)
    seed = int(base_cfg.get("seed", 42))
    set_seed(seed)

    out_root = Path(args.out_root)
    config_out_dir = Path(args.config_out_dir)

    ensure_dir(str(out_root))
    ensure_dir(str(config_out_dir))

    generated_configs = []

    for idx, (variant_name, overrides) in enumerate(OOD_VARIANTS.items()):
        print(f"\n[variant] {variant_name}")

        data_cfg = deepcopy(base_cfg["data"])
        data_cfg.update(overrides)

        variant_dir = out_root / variant_name
        ensure_dir(str(variant_dir))

        sim_cfg = build_sim_config(data_cfg)

        states, edges = generate_dataset(
            num_sequences=int(args.num_test),
            cfg=sim_cfg,
            seed=seed + 6000 + idx * 101,
        )

        test_path = variant_dir / "test.npz"

        np.savez_compressed(
            test_path,
            states=states,
            edges=edges,
        )

        print(f"[saved] {test_path} states={states.shape} edges={edges.shape}")

        # Write matching config.
        cfg_for_yaml = deepcopy(base_cfg)
        cfg_for_yaml["data"].update(overrides)
        cfg_for_yaml["data"]["out_dir"] = str(variant_dir)

        if variant_name == "ood_long_horizon":
            cfg_for_yaml["evaluation"]["rollout_steps"] = 59
        else:
            cfg_for_yaml["evaluation"]["rollout_steps"] = min(
                int(cfg_for_yaml["data"]["sequence_length"]) - 1,
                39,
            )

        cfg_for_yaml["training"]["checkpoint_dir"] = "checkpoints_phase2_physics"
        cfg_for_yaml["evaluation"]["output_dir"] = f"outputs_phase6_ood/{variant_name}"

        out_cfg = config_out_dir / f"synthetic_phase6_{variant_name}.yaml"

        with open(out_cfg, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_for_yaml, f, sort_keys=False)

        generated_configs.append(out_cfg)
        print(f"[config] {out_cfg}")

    print("\n[done] generated OOD test sets and configs")
    print("Configs:")
    for path in generated_configs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
