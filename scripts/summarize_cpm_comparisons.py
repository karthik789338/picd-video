#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_picd_normal(rows, setting, path):
    path = Path(path)
    if not path.exists():
        print(f"[missing] {path}")
        return

    data = load_json(path)

    rows.append(
        {
            "setting": setting,
            "model": data["model"],
            "eval_type": "normal_rollout",
            "rollout_ade": data["rollout"]["ade"],
            "rollout_fde": data["rollout"]["fde"],
            "best_edge_f1": data.get("graph", {}).get("best_edge_f1"),
            "edge_ap": data.get("graph", {}).get("edge_ap"),
            "edge_roc_auc": data.get("graph", {}).get("edge_roc_auc"),
            "notes": "",
        }
    )


def add_cpm_normal(rows, setting, model_name, path):
    path = Path(path)
    if not path.exists():
        print(f"[missing] {path}")
        return

    data = load_json(path)

    rows.append(
        {
            "setting": setting,
            "model": model_name,
            "eval_type": "normal_rollout",
            "rollout_ade": data["rollout"]["ade"],
            "rollout_fde": data["rollout"]["fde"],
            "best_edge_f1": None,
            "edge_ap": None,
            "edge_roc_auc": None,
            "notes": "No explicit graph output",
        }
    )


def add_picd_cophy_cf(rows, setting, path, model_name):
    path = Path(path)
    if not path.exists():
        print(f"[missing] {path}")
        return

    data = load_json(path)

    rows.append(
        {
            "setting": setting,
            "model": model_name,
            "eval_type": "cd_counterfactual",
            "rollout_ade": data["trajectory"]["ade"],
            "rollout_fde": data["trajectory"]["fde"],
            "best_edge_f1": data.get("graph", {}).get("best_edge_f1"),
            "edge_ap": data.get("graph", {}).get("edge_ap"),
            "edge_roc_auc": data.get("graph", {}).get("edge_roc_auc"),
            "notes": "",
        }
    )


def add_cpm_cophy_cf(rows, setting, model_name, path):
    path = Path(path)
    if not path.exists():
        print(f"[missing] {path}")
        return

    data = load_json(path)

    rows.append(
        {
            "setting": setting,
            "model": model_name,
            "eval_type": "cd_counterfactual",
            "rollout_ade": data["trajectory"]["ade"],
            "rollout_fde": data["trajectory"]["fde"],
            "best_edge_f1": None,
            "edge_ap": None,
            "edge_roc_auc": None,
            "notes": "No explicit graph output",
        }
    )


def main():
    rows = []

    # Synthetic oracle.
    add_picd_normal(rows, "synthetic_oracle", "outputs_phase2_physics/eval_dynamic_test.json")
    add_picd_normal(rows, "synthetic_oracle", "outputs_phase2_physics/eval_static_test.json")
    add_picd_normal(rows, "synthetic_oracle", "outputs_phase2_physics/eval_nograph_test.json")
    add_cpm_normal(rows, "synthetic_oracle", "cpm_gru", "outputs_cpm/synthetic_phase2/eval_cpm_test.json")

    # CoPhy CollisionCF_4 normal rollout.
    add_picd_normal(rows, "cophy_collisionCF4", "outputs_cophy/collisionCF_4_v2/eval_dynamic_test.json")
    add_picd_normal(rows, "cophy_collisionCF4", "outputs_cophy/collisionCF_4_v2/eval_static_test.json")
    add_picd_normal(rows, "cophy_collisionCF4", "outputs_cophy/collisionCF_4_v2/eval_nograph_test.json")
    add_cpm_normal(rows, "cophy_collisionCF4", "cpm_gru_zeroshot", "outputs_cpm/cophy_collisionCF_4_v2_zeroshot/eval_cpm_test.json")
    add_cpm_normal(rows, "cophy_collisionCF4", "cpm_gru_finetuned", "outputs_cpm/cophy_collisionCF_4_v2/eval_cpm_test.json")

    # CoPhy CollisionCF_4 CD counterfactual.
    add_picd_cophy_cf(
        rows,
        "cophy_collisionCF4",
        "outputs_cophy/collisionCF_4_v2/counterfactual/eval_cophy_cf_dynamic.json",
        "dynamic",
    )
    add_picd_cophy_cf(
        rows,
        "cophy_collisionCF4",
        "outputs_cophy/collisionCF_4_v2/counterfactual/eval_cophy_cf_static.json",
        "static",
    )
    add_picd_cophy_cf(
        rows,
        "cophy_collisionCF4",
        "outputs_cophy/collisionCF_4_v2/counterfactual/eval_cophy_cf_nograph.json",
        "nograph",
    )
    add_cpm_cophy_cf(
        rows,
        "cophy_collisionCF4",
        "cpm_gru_zeroshot",
        "outputs_cpm/cophy_collisionCF_4_v2_zeroshot/eval_cpm_cophy_cd.json",
    )
    add_cpm_cophy_cf(
        rows,
        "cophy_collisionCF4",
        "cpm_gru_finetuned",
        "outputs_cpm/cophy_collisionCF_4_v2/eval_cpm_cophy_cd.json",
    )

    df = pd.DataFrame(rows)
    df = df.sort_values(["setting", "eval_type", "rollout_ade"])

    out_dir = Path("paper_tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "cpm_comparison_table.csv"
    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
