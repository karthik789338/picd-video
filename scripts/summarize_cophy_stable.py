#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    root = Path("outputs_cophy/ballsCF_9_v2/stable")

    rows = []

    for path in sorted(root.glob("eval_cophy_stable_*.json")):
        data = load_json(path)

        mode = "AB normal rollout" if "_ab_" in path.name else "CD counterfactual rollout"

        rows.append(
            {
                "setting": mode,
                "model": data["model"],
                "rollout_ade": data["trajectory"]["ade"],
                "rollout_fde": data["trajectory"]["fde"],
                "best_edge_f1": data["graph"]["best_edge_f1"],
                "edge_f1": data["graph"]["edge_f1"],
                "edge_ap": data["graph"]["edge_ap"],
                "edge_roc_auc": data["graph"]["edge_roc_auc"],
                "edge_positive_rate_true": data["graph"].get("edge_positive_rate_true"),
                "edge_positive_rate_pred": data["graph"].get("edge_positive_rate_pred"),
            }
        )

    df = pd.DataFrame(rows)

    if df.empty:
        raise SystemExit("No stable CoPhy outputs found.")

    df = df.sort_values(["setting", "rollout_ade"])

    out_path = root / "summary_cophy_ballsCF_9_v2_stable.csv"
    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
