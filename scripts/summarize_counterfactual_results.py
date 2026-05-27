#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_result(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_result(path: Path) -> list[dict]:
    data = load_result(path)

    rows = []

    for intervention, metrics in data["interventions"].items():
        row = {
            "file": str(path),
            "model": data["model"],
            "input_type": data.get("input_type", "oracle_state"),
            "intervention": intervention,
            "cf_ade": metrics.get("cf_ade"),
            "cf_fde": metrics.get("cf_fde"),
            "cf_contact_f1": metrics.get("cf_contact_f1"),
            "cf_contact_f1_tol1": metrics.get("cf_contact_f1_tol1"),
            "cf_contact_f1_tol2": metrics.get("cf_contact_f1_tol2"),
            "cf_contact_precision": metrics.get("cf_contact_precision"),
            "cf_contact_recall": metrics.get("cf_contact_recall"),
        }

        rows.append(row)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--files",
        nargs="+",
        required=True,
        help="Counterfactual JSON files.",
    )
    parser.add_argument(
        "--out_csv",
        default="outputs_counterfactual_summary.csv",
    )
    args = parser.parse_args()

    rows = []

    for file_name in args.files:
        rows.extend(flatten_result(Path(file_name)))

    df = pd.DataFrame(rows)

    sort_cols = ["input_type", "intervention", "model"]
    df = df.sort_values(sort_cols)

    print(df.to_string(index=False))

    out_path = Path(args.out_csv)
    df.to_csv(out_path, index=False)

    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
