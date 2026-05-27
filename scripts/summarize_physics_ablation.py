#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    root = Path("outputs_physics_ablation")
    rows = []

    for path in sorted(root.glob("*/eval_dynamic_test.json")):
        ablation = path.parent.name
        data = load_json(path)
        physics = data.get("physics", {})

        rows.append(
            {
                "ablation": ablation,
                "model": data["model"],
                "rollout_ade": data["rollout"]["ade"],
                "rollout_fde": data["rollout"]["fde"],
                "best_edge_f1": data["graph"]["best_edge_f1"],
                "edge_ap": data["graph"]["edge_ap"],
                "edge_roc_auc": data["graph"]["edge_roc_auc"],
                "momentum_drift_final": physics.get("rollout_momentum_drift_final"),
                "energy_abs_drift_final": physics.get("rollout_energy_abs_drift_final"),
                "contact_violation_rate": physics.get("graph_contact_violation_rate"),
            }
        )

    df = pd.DataFrame(rows)

    if df.empty:
        raise SystemExit("No ablation outputs found.")

    df = df.sort_values("ablation")

    out_dir = Path("paper_tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "physics_ablation_table.csv"
    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
