#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_eval(path: Path) -> dict:
    data = load_json(path)

    variant = path.parent.name

    return {
        "variant": variant,
        "model": data["model"],
        "one_step_ade": data["one_step"]["ade"],
        "one_step_fde": data["one_step"]["fde"],
        "rollout_ade": data["rollout"]["ade"],
        "rollout_fde": data["rollout"]["fde"],
        "edge_f1": data["graph"]["edge_f1"],
        "best_edge_f1": data["graph"]["best_edge_f1"],
        "edge_ap": data["graph"]["edge_ap"],
        "edge_roc_auc": data["graph"]["edge_roc_auc"],
        "momentum_drift_final": data.get("physics", {}).get("rollout_momentum_drift_final"),
        "energy_drift_final": data.get("physics", {}).get("rollout_energy_abs_drift_final"),
        "contact_violation_rate": data.get("physics", {}).get("graph_contact_violation_rate"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs_phase6_ood")
    parser.add_argument("--out_csv", default="outputs_phase6_ood/summary_phase6_ood.csv")
    args = parser.parse_args()

    root = Path(args.root)

    rows = []

    for path in sorted(root.glob("*/eval_*_test.json")):
        rows.append(flatten_eval(path))

    df = pd.DataFrame(rows)

    if df.empty:
        raise SystemExit(f"No eval JSON files found under {root}")

    df = df.sort_values(["variant", "model"])

    print(df.to_string(index=False))

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_path, index=False)
    print(f"\n[saved] {out_path}")

    # Create winner table by rollout ADE.
    winners = (
        df.sort_values(["variant", "rollout_ade"])
        .groupby("variant")
        .head(1)
        [["variant", "model", "rollout_ade", "rollout_fde", "best_edge_f1"]]
    )

    winner_path = out_path.parent / "summary_phase6_ood_winners.csv"
    winners.to_csv(winner_path, index=False)

    print("\n[rollout ADE winners]")
    print(winners.to_string(index=False))
    print(f"\n[saved] {winner_path}")


if __name__ == "__main__":
    main()
