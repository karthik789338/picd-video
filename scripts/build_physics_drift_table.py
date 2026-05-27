#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


EVAL_GROUPS = {
    "oracle_phase2": [
        "outputs_phase2_physics/eval_dynamic_test.json",
        "outputs_phase2_physics/eval_static_test.json",
        "outputs_phase2_physics/eval_nograph_test.json",
    ],
    "smoothed_keypoint": [
        "outputs_phase4_keypoint_smooth/eval_keypoint_dynamic_test.json",
        "outputs_phase4_keypoint_smooth/eval_keypoint_static_test.json",
        "outputs_phase4_keypoint_smooth/eval_keypoint_nograph_test.json",
    ],
    "rendered_detector": [
        "outputs_phase5_rendered_detector/eval_keypoint_dynamic_test.json",
        "outputs_phase5_rendered_detector/eval_keypoint_static_test.json",
        "outputs_phase5_rendered_detector/eval_keypoint_nograph_test.json",
    ],
    "cnn_detector": [
        "outputs_phase5_cnn_detector/eval_keypoint_dynamic_test.json",
        "outputs_phase5_cnn_detector/eval_keypoint_static_test.json",
        "outputs_phase5_cnn_detector/eval_keypoint_nograph_test.json",
    ],
    "heatmap_detector": [
        "outputs_phase5_heatmap_detector/eval_keypoint_dynamic_test.json",
        "outputs_phase5_heatmap_detector/eval_keypoint_static_test.json",
        "outputs_phase5_heatmap_detector/eval_keypoint_nograph_test.json",
    ],
}


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    rows = []

    for setting, files in EVAL_GROUPS.items():
        for file_name in files:
            path = Path(file_name)
            if not path.exists():
                print(f"[missing] {path}")
                continue

            data = load_json(path)
            physics = data.get("physics", {})

            rows.append(
                {
                    "setting": setting,
                    "model": data["model"],
                    "rollout_ade": data["rollout"]["ade"],
                    "rollout_fde": data["rollout"]["fde"],
                    "best_edge_f1": data["graph"]["best_edge_f1"],
                    "momentum_drift_mean": physics.get("rollout_momentum_drift_mean"),
                    "momentum_drift_final": physics.get("rollout_momentum_drift_final"),
                    "energy_abs_drift_mean": physics.get("rollout_energy_abs_drift_mean"),
                    "energy_abs_drift_final": physics.get("rollout_energy_abs_drift_final"),
                    "contact_violation_rate": physics.get("graph_contact_violation_rate"),
                    "predicted_edge_rate": physics.get("graph_predicted_edge_rate"),
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(["setting", "model"])

    out_dir = Path("paper_tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "physics_drift_table.csv"
    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
