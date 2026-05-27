#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    root = Path("outputs_clevrer_route2_transfer")

    rows = []

    for path in sorted(root.glob("eval_clevrer_route2_*.json")):
        data = load_json(path)

        rows.append(
            {
                "model": data["model"],
                "num_sequences": data["num_sequences"],
                "one_step_ade": data["one_step"]["ade"],
                "rollout_ade": data["rollout"]["ade"],
                "rollout_fde": data["rollout"]["fde"],
                "edge_f1": data["graph"]["edge_f1"],
                "best_edge_f1": data["graph"]["best_edge_f1"],
                "edge_ap": data["graph"]["edge_ap"],
                "edge_roc_auc": data["graph"]["edge_roc_auc"],
                "momentum_drift_final": data["physics"].get("rollout_momentum_drift_final"),
                "energy_drift_final": data["physics"].get("rollout_energy_abs_drift_final"),
                "contact_violation_rate": data["physics"].get("graph_contact_violation_rate"),
            }
        )

    df = pd.DataFrame(rows)

    if df.empty:
        raise SystemExit("No CLEVRER Route 2 outputs found.")

    df = df.sort_values("rollout_ade")

    out_path = root / "summary_clevrer_route2_transfer.csv"
    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
