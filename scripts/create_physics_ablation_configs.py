#!/usr/bin/env python
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

from src.utils.config import ensure_dir, load_config


ABLATIONS = {
    "full": {},
    "no_physics": {
        "physics.enabled": False,
    },
    "no_contact_consistency": {
        "physics.contact_consistency_weight": 0.0,
    },
    "no_temporal_smoothness": {
        "physics.temporal_smoothness_weight": 0.0,
    },
    "no_momentum": {
        "physics.momentum_weight": 0.0,
    },
    "no_energy": {
        "physics.energy_weight": 0.0,
    },
    "no_action_reaction": {
        "physics.action_reaction_weight": 0.0,
    },
    "contact_only": {
        "physics.temporal_smoothness_weight": 0.0,
        "physics.momentum_weight": 0.0,
        "physics.energy_weight": 0.0,
        "physics.action_reaction_weight": 0.0,
    },
    "dynamics_only_physics": {
        "physics.contact_consistency_weight": 0.0,
        "physics.temporal_smoothness_weight": 0.0,
    },
}


def set_nested(cfg: dict, dotted_key: str, value) -> None:
    parts = dotted_key.split(".")
    cur = cfg

    for p in parts[:-1]:
        cur = cur[p]

    cur[parts[-1]] = value


def main() -> None:
    base = load_config("configs/synthetic_phase2_physics.yaml")

    out_dir = Path("configs/physics_ablation")
    ensure_dir(str(out_dir))

    for name, overrides in ABLATIONS.items():
        cfg = deepcopy(base)

        cfg["training"]["checkpoint_dir"] = f"checkpoints_physics_ablation/{name}"
        cfg["evaluation"]["output_dir"] = f"outputs_physics_ablation/{name}"
        cfg["training"]["epochs"] = 60

        for key, value in overrides.items():
            set_nested(cfg, key, value)

        out_path = out_dir / f"synthetic_phase2_ablation_{name}.yaml"

        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
