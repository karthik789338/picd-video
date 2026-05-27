#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out_csv", default=None)
    args = parser.parse_args()

    root = Path(args.root)

    rows = []

    for path in sorted((root / "stable").glob("eval_cophy_stable_*.json")):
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

    if not rows:
        raise SystemExit(f"No stable CoPhy outputs found under {root / 'stable'}")

    df = pd.DataFrame(rows)
    df = df.sort_values(["setting", "rollout_ade"])

    if args.out_csv is None:
        out_path = root / f"summary_{root.name}_stable.csv"
    else:
        out_path = Path(args.out_csv)

    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
