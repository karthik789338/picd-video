#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def eval_row(path: str | Path, setting: str) -> dict:
    data = load_json(path)

    return {
        "setting": setting,
        "model": data["model"],
        "one_step_ade": data["one_step"]["ade"],
        "rollout_ade": data["rollout"]["ade"],
        "rollout_fde": data["rollout"]["fde"],
        "edge_f1": data["graph"]["edge_f1"],
        "best_edge_f1": data["graph"]["best_edge_f1"],
        "edge_ap": data["graph"]["edge_ap"],
        "edge_roc_auc": data["graph"]["edge_roc_auc"],
        "momentum_drift_final": data.get("physics", {}).get("rollout_momentum_drift_final"),
        "energy_drift_final": data.get("physics", {}).get("rollout_energy_abs_drift_final"),
    }


def counterfactual_rows(path: str | Path, setting: str) -> list[dict]:
    data = load_json(path)

    rows = []

    for intervention, metrics in data["interventions"].items():
        rows.append(
            {
                "setting": setting,
                "model": data["model"],
                "intervention": intervention,
                "cf_ade": metrics["cf_ade"],
                "cf_fde": metrics["cf_fde"],
                "cf_contact_f1": metrics.get("cf_contact_f1"),
                "cf_contact_f1_tol1": metrics.get("cf_contact_f1_tol1"),
                "cf_contact_f1_tol2": metrics.get("cf_contact_f1_tol2"),
            }
        )

    return rows


def main() -> None:
    out_dir = Path("paper_tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: Oracle in-distribution graph + rollout.
    table1_files = [
        ("Oracle Phase 2", "outputs_phase2_physics/eval_dynamic_test.json"),
        ("Oracle Phase 2", "outputs_phase2_physics/eval_static_test.json"),
        ("Oracle Phase 2", "outputs_phase2_physics/eval_nograph_test.json"),
    ]

    rows = []
    for setting, path in table1_files:
        if Path(path).exists():
            rows.append(eval_row(path, setting))

    df1 = pd.DataFrame(rows)
    df1.to_csv(out_dir / "table1_oracle_rollout_graph.csv", index=False)

    # Table 2: Oracle counterfactuals.
    table2_files = [
        ("Oracle Phase 3", "outputs_phase3_counterfactual/counterfactual_dynamic_test.json"),
        ("Oracle Phase 3", "outputs_phase3_counterfactual/counterfactual_static_test.json"),
        ("Oracle Phase 3", "outputs_phase3_counterfactual/counterfactual_nograph_test.json"),
    ]

    rows = []
    for setting, path in table2_files:
        if Path(path).exists():
            rows.extend(counterfactual_rows(path, setting))

    df2 = pd.DataFrame(rows)
    df2.to_csv(out_dir / "table2_oracle_counterfactual.csv", index=False)

    # Table 3: visual bridge rollout/graph.
    table3_files = [
        ("Smoothed keypoint", "outputs_phase4_keypoint_smooth/eval_keypoint_dynamic_test.json"),
        ("Smoothed keypoint", "outputs_phase4_keypoint_smooth/eval_keypoint_static_test.json"),
        ("Smoothed keypoint", "outputs_phase4_keypoint_smooth/eval_keypoint_nograph_test.json"),
        ("Rendered detector", "outputs_phase5_rendered_detector/eval_keypoint_dynamic_test.json"),
        ("Rendered detector", "outputs_phase5_rendered_detector/eval_keypoint_static_test.json"),
        ("Rendered detector", "outputs_phase5_rendered_detector/eval_keypoint_nograph_test.json"),
        ("CNN detector", "outputs_phase5_cnn_detector/eval_keypoint_dynamic_test.json"),
        ("CNN detector", "outputs_phase5_cnn_detector/eval_keypoint_static_test.json"),
        ("CNN detector", "outputs_phase5_cnn_detector/eval_keypoint_nograph_test.json"),
        ("Heatmap detector", "outputs_phase5_heatmap_detector/eval_keypoint_dynamic_test.json"),
        ("Heatmap detector", "outputs_phase5_heatmap_detector/eval_keypoint_static_test.json"),
        ("Heatmap detector", "outputs_phase5_heatmap_detector/eval_keypoint_nograph_test.json"),
    ]

    rows = []
    for setting, path in table3_files:
        if Path(path).exists():
            rows.append(eval_row(path, setting))

    df3 = pd.DataFrame(rows)
    df3.to_csv(out_dir / "table3_visual_bridge_rollout_graph.csv", index=False)

    # Table 4: visual bridge counterfactuals.
    table4_files = [
        ("Smoothed keypoint", "outputs_phase4b_keypoint_counterfactual/counterfactual_keypoint_dynamic_test.json"),
        ("Smoothed keypoint", "outputs_phase4b_keypoint_counterfactual/counterfactual_keypoint_static_test.json"),
        ("Smoothed keypoint", "outputs_phase4b_keypoint_counterfactual/counterfactual_keypoint_nograph_test.json"),
        ("Rendered detector", "outputs_phase5_rendered_detector_counterfactual/counterfactual_keypoint_dynamic_test.json"),
        ("Rendered detector", "outputs_phase5_rendered_detector_counterfactual/counterfactual_keypoint_static_test.json"),
        ("Rendered detector", "outputs_phase5_rendered_detector_counterfactual/counterfactual_keypoint_nograph_test.json"),
        ("CNN detector", "outputs_phase5_cnn_detector_counterfactual/counterfactual_keypoint_dynamic_test.json"),
        ("CNN detector", "outputs_phase5_cnn_detector_counterfactual/counterfactual_keypoint_static_test.json"),
        ("CNN detector", "outputs_phase5_cnn_detector_counterfactual/counterfactual_keypoint_nograph_test.json"),
        ("Heatmap detector", "outputs_phase5_heatmap_detector_counterfactual/counterfactual_keypoint_dynamic_test.json"),
        ("Heatmap detector", "outputs_phase5_heatmap_detector_counterfactual/counterfactual_keypoint_static_test.json"),
        ("Heatmap detector", "outputs_phase5_heatmap_detector_counterfactual/counterfactual_keypoint_nograph_test.json"),
    ]

    rows = []
    for setting, path in table4_files:
        if Path(path).exists():
            rows.extend(counterfactual_rows(path, setting))

    df4 = pd.DataFrame(rows)
    df4.to_csv(out_dir / "table4_visual_bridge_counterfactual.csv", index=False)

    # Table 5: OOD.
    ood_path = Path("outputs_phase6_ood/summary_phase6_ood.csv")
    if ood_path.exists():
        df5 = pd.read_csv(ood_path)
        df5.to_csv(out_dir / "table5_ood_generalization.csv", index=False)

    print("[saved] paper tables:")
    for path in sorted(out_dir.glob("*.csv")):
        print(f"  {path}")


if __name__ == "__main__":
    main()
