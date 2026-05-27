#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr


SETTINGS = [
    {
        "setting": "oracle",
        "eval_files": {
            "dynamic": "outputs_phase2_physics/eval_dynamic_test.json",
            "static": "outputs_phase2_physics/eval_static_test.json",
            "nograph": "outputs_phase2_physics/eval_nograph_test.json",
        },
        "cf_files": {
            "dynamic": "outputs_phase3_counterfactual/counterfactual_dynamic_test.json",
            "static": "outputs_phase3_counterfactual/counterfactual_static_test.json",
            "nograph": "outputs_phase3_counterfactual/counterfactual_nograph_test.json",
        },
    },
    {
        "setting": "smoothed_keypoint",
        "eval_files": {
            "dynamic": "outputs_phase4_keypoint_smooth/eval_keypoint_dynamic_test.json",
            "static": "outputs_phase4_keypoint_smooth/eval_keypoint_static_test.json",
            "nograph": "outputs_phase4_keypoint_smooth/eval_keypoint_nograph_test.json",
        },
        "cf_files": {
            "dynamic": "outputs_phase4b_keypoint_counterfactual/counterfactual_keypoint_dynamic_test.json",
            "static": "outputs_phase4b_keypoint_counterfactual/counterfactual_keypoint_static_test.json",
            "nograph": "outputs_phase4b_keypoint_counterfactual/counterfactual_keypoint_nograph_test.json",
        },
    },
    {
        "setting": "rendered_detector",
        "eval_files": {
            "dynamic": "outputs_phase5_rendered_detector/eval_keypoint_dynamic_test.json",
            "static": "outputs_phase5_rendered_detector/eval_keypoint_static_test.json",
            "nograph": "outputs_phase5_rendered_detector/eval_keypoint_nograph_test.json",
        },
        "cf_files": {
            "dynamic": "outputs_phase5_rendered_detector_counterfactual/counterfactual_keypoint_dynamic_test.json",
            "static": "outputs_phase5_rendered_detector_counterfactual/counterfactual_keypoint_static_test.json",
            "nograph": "outputs_phase5_rendered_detector_counterfactual/counterfactual_keypoint_nograph_test.json",
        },
    },
    {
        "setting": "cnn_detector",
        "eval_files": {
            "dynamic": "outputs_phase5_cnn_detector/eval_keypoint_dynamic_test.json",
            "static": "outputs_phase5_cnn_detector/eval_keypoint_static_test.json",
            "nograph": "outputs_phase5_cnn_detector/eval_keypoint_nograph_test.json",
        },
        "cf_files": {
            "dynamic": "outputs_phase5_cnn_detector_counterfactual/counterfactual_keypoint_dynamic_test.json",
            "static": "outputs_phase5_cnn_detector_counterfactual/counterfactual_keypoint_static_test.json",
            "nograph": "outputs_phase5_cnn_detector_counterfactual/counterfactual_keypoint_nograph_test.json",
        },
    },
    {
        "setting": "heatmap_detector",
        "eval_files": {
            "dynamic": "outputs_phase5_heatmap_detector/eval_keypoint_dynamic_test.json",
            "static": "outputs_phase5_heatmap_detector/eval_keypoint_static_test.json",
            "nograph": "outputs_phase5_heatmap_detector/eval_keypoint_nograph_test.json",
        },
        "cf_files": {
            "dynamic": "outputs_phase5_heatmap_detector_counterfactual/counterfactual_keypoint_dynamic_test.json",
            "static": "outputs_phase5_heatmap_detector_counterfactual/counterfactual_keypoint_static_test.json",
            "nograph": "outputs_phase5_heatmap_detector_counterfactual/counterfactual_keypoint_nograph_test.json",
        },
    },
]


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_load(path: str | Path):
    path = Path(path)
    if not path.exists():
        print(f"[missing] {path}")
        return None
    return load_json(path)


def build_rows() -> pd.DataFrame:
    rows = []

    for setting in SETTINGS:
        setting_name = setting["setting"]

        for model, eval_path in setting["eval_files"].items():
            eval_data = safe_load(eval_path)
            cf_data = safe_load(setting["cf_files"][model])

            if eval_data is None or cf_data is None:
                continue

            graph = eval_data["graph"]

            for intervention, metrics in cf_data["interventions"].items():
                rows.append(
                    {
                        "setting": setting_name,
                        "model": model,
                        "intervention": intervention,
                        "best_edge_f1": graph.get("best_edge_f1"),
                        "edge_f1": graph.get("edge_f1"),
                        "edge_ap": graph.get("edge_ap"),
                        "edge_roc_auc": graph.get("edge_roc_auc"),
                        "cf_ade": metrics.get("cf_ade"),
                        "cf_fde": metrics.get("cf_fde"),
                        "cf_contact_f1": metrics.get("cf_contact_f1"),
                        "cf_contact_f1_tol1": metrics.get("cf_contact_f1_tol1"),
                        "cf_contact_f1_tol2": metrics.get("cf_contact_f1_tol2"),
                    }
                )

    return pd.DataFrame(rows)


def corr_row(df: pd.DataFrame, x: str, y: str, group: str) -> dict:
    clean = df[[x, y]].dropna()

    if len(clean) < 3 or clean[x].nunique() < 2 or clean[y].nunique() < 2:
        return {
            "group": group,
            "x": x,
            "y": y,
            "n": len(clean),
            "pearson_r": None,
            "pearson_p": None,
            "spearman_r": None,
            "spearman_p": None,
        }

    pr, pp = pearsonr(clean[x], clean[y])
    sr, sp = spearmanr(clean[x], clean[y])

    return {
        "group": group,
        "x": x,
        "y": y,
        "n": len(clean),
        "pearson_r": pr,
        "pearson_p": pp,
        "spearman_r": sr,
        "spearman_p": sp,
    }


def main() -> None:
    out_dir = Path("paper_tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_rows()
    raw_path = out_dir / "h3_graph_counterfactual_pairs.csv"
    df.to_csv(raw_path, index=False)

    corr_rows = []

    x_cols = ["best_edge_f1", "edge_ap", "edge_roc_auc"]
    y_cols = ["cf_ade", "cf_fde", "cf_contact_f1", "cf_contact_f1_tol1", "cf_contact_f1_tol2"]

    for x in x_cols:
        for y in y_cols:
            corr_rows.append(corr_row(df, x, y, group="all_settings"))

    for setting_name, sub in df.groupby("setting"):
        for x in x_cols:
            for y in y_cols:
                corr_rows.append(corr_row(sub, x, y, group=setting_name))

    corr_df = pd.DataFrame(corr_rows)
    corr_path = out_dir / "h3_graph_counterfactual_correlations.csv"
    corr_df.to_csv(corr_path, index=False)

    print("\n[H3 pairs]")
    print(df.to_string(index=False))

    print("\n[H3 correlations]")
    print(corr_df.to_string(index=False))

    print(f"\n[saved] {raw_path}")
    print(f"[saved] {corr_path}")


if __name__ == "__main__":
    main()
