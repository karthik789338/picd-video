#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_num(x):
    try:
        return float(x)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Example: outputs_cophy/ballsCF_9")
    parser.add_argument("--out_csv", default=None)
    args = parser.parse_args()

    normal_root = Path(args.root)
    cf_root = normal_root / "counterfactual"

    rows = []

    for path in sorted(normal_root.glob("eval_*_test.json")):
        data = load_json(path)
        rows.append(
            {
                "setting": "AB normal rollout",
                "model": data["model"],
                "rollout_ade": safe_num(data["rollout"]["ade"]),
                "rollout_fde": safe_num(data["rollout"]["fde"]),
                "best_edge_f1": safe_num(data["graph"]["best_edge_f1"]),
                "edge_f1": safe_num(data["graph"]["edge_f1"]),
                "edge_ap": safe_num(data["graph"]["edge_ap"]),
                "edge_roc_auc": safe_num(data["graph"]["edge_roc_auc"]),
                "edge_positive_rate_true": safe_num(data["graph"].get("edge_positive_rate_true")),
                "edge_positive_rate_pred": safe_num(data["graph"].get("edge_positive_rate_pred")),
            }
        )

    for path in sorted(cf_root.glob("eval_cophy_cf_*.json")):
        data = load_json(path)
        rows.append(
            {
                "setting": "CD counterfactual rollout",
                "model": data["model"],
                "rollout_ade": safe_num(data["trajectory"]["ade"]),
                "rollout_fde": safe_num(data["trajectory"]["fde"]),
                "best_edge_f1": safe_num(data["graph"]["best_edge_f1"]),
                "edge_f1": safe_num(data["graph"]["edge_f1"]),
                "edge_ap": safe_num(data["graph"]["edge_ap"]),
                "edge_roc_auc": safe_num(data["graph"]["edge_roc_auc"]),
                "edge_positive_rate_true": safe_num(data["graph"].get("edge_positive_rate_true")),
                "edge_positive_rate_pred": safe_num(data["graph"].get("edge_positive_rate_pred")),
            }
        )

    df = pd.DataFrame(rows)

    if df.empty:
        raise SystemExit(f"No CoPhy outputs found under {normal_root}")

    df = df.sort_values(["setting", "model"])

    if args.out_csv is None:
        out_path = normal_root / f"summary_{normal_root.name}.csv"
    else:
        out_path = Path(args.out_csv)

    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
