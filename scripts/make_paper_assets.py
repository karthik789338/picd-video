#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


TABLE_DIR = Path("paper_tables")
OUT_TABLE_DIR = Path("paper_assets/tables")
OUT_FIG_DIR = Path("paper_assets/figures")


def ensure_dirs():
    OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)


def pretty_float(x, digits=3):
    if pd.isna(x):
        return ""
    return f"{float(x):.{digits}f}"


def save_latex(df: pd.DataFrame, out_name: str, caption: str, label: str):
    out_path = OUT_TABLE_DIR / out_name

    latex = df.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
        column_format="l" * len(df.columns),
        float_format=lambda x: f"{x:.3f}",
    )

    out_path.write_text(latex, encoding="utf-8")
    print(f"[saved] {out_path}")


def table_oracle_rollout_graph():
    path = TABLE_DIR / "table1_oracle_rollout_graph.csv"
    df = pd.read_csv(path)

    keep = [
        "model",
        "rollout_ade",
        "rollout_fde",
        "best_edge_f1",
        "edge_ap",
        "edge_roc_auc",
    ]

    df = df[keep].copy()
    df.columns = [
        "Model",
        "Rollout ADE ↓",
        "Rollout FDE ↓",
        "Best Edge F1 ↑",
        "Edge AP ↑",
        "Edge ROC-AUC ↑",
    ]

    save_latex(
        df,
        "table1_oracle_rollout_graph.tex",
        "Oracle-state rollout and graph recovery results.",
        "tab:oracle_rollout_graph",
    )


def table_oracle_counterfactual():
    path = TABLE_DIR / "table2_oracle_counterfactual.csv"
    df = pd.read_csv(path)

    keep = [
        "model",
        "intervention",
        "cf_ade",
        "cf_fde",
        "cf_contact_f1",
        "cf_contact_f1_tol1",
        "cf_contact_f1_tol2",
    ]

    df = df[keep].copy()
    df.columns = [
        "Model",
        "Intervention",
        "CF ADE ↓",
        "CF FDE ↓",
        "Contact F1 ↑",
        "Contact F1@1 ↑",
        "Contact F1@2 ↑",
    ]

    save_latex(
        df,
        "table2_oracle_counterfactual.tex",
        "Oracle-state counterfactual results under velocity, mass, and object-removal interventions.",
        "tab:oracle_counterfactual",
    )


def table_visual_bridge():
    path = TABLE_DIR / "table3_visual_bridge_rollout_graph.csv"
    df = pd.read_csv(path)

    keep = [
        "setting",
        "model",
        "rollout_ade",
        "rollout_fde",
        "best_edge_f1",
        "edge_ap",
    ]

    df = df[keep].copy()
    df.columns = [
        "Input Setting",
        "Model",
        "Rollout ADE ↓",
        "Rollout FDE ↓",
        "Best Edge F1 ↑",
        "Edge AP ↑",
    ]

    save_latex(
        df,
        "table3_visual_bridge_rollout_graph.tex",
        "Staged perception bridge from structured keypoints to rendered and learned visual states.",
        "tab:visual_bridge",
    )


def table_ood():
    path = TABLE_DIR / "table5_ood_generalization.csv"
    df = pd.read_csv(path)

    keep = [
        "variant",
        "model",
        "rollout_ade",
        "rollout_fde",
        "best_edge_f1",
        "edge_ap",
        "edge_roc_auc",
    ]

    df = df[keep].copy()
    df.columns = [
        "OOD Variant",
        "Model",
        "Rollout ADE ↓",
        "Rollout FDE ↓",
        "Best Edge F1 ↑",
        "Edge AP ↑",
        "Edge ROC-AUC ↑",
    ]

    save_latex(
        df,
        "table4_ood_generalization.tex",
        "OOD generalization under unseen mass, velocity, object count, density, and horizon shifts.",
        "tab:ood_generalization",
    )


def table_h3_correlation():
    path = TABLE_DIR / "h3_graph_counterfactual_correlations.csv"
    df = pd.read_csv(path)

    df = df[
        (df["group"] == "all_settings")
        & (df["x"].isin(["best_edge_f1", "edge_ap", "edge_roc_auc"]))
        & (df["y"].isin(["cf_ade", "cf_fde", "cf_contact_f1", "cf_contact_f1_tol1"]))
    ].copy()

    df = df[
        [
            "x",
            "y",
            "n",
            "pearson_r",
            "pearson_p",
            "spearman_r",
            "spearman_p",
        ]
    ]

    df.columns = [
        "Graph Metric",
        "CF Metric",
        "N",
        "Pearson r",
        "Pearson p",
        "Spearman ρ",
        "Spearman p",
    ]

    save_latex(
        df,
        "table5_h3_graph_counterfactual_correlation.tex",
        "Correlation between graph quality and counterfactual quality across settings.",
        "tab:h3_correlation",
    )


def table_physics_ablation():
    path = TABLE_DIR / "physics_ablation_table.csv"
    df = pd.read_csv(path)

    keep = [
        "ablation",
        "rollout_ade",
        "rollout_fde",
        "best_edge_f1",
        "edge_ap",
        "momentum_drift_final",
        "energy_abs_drift_final",
        "contact_violation_rate",
    ]

    df = df[keep].copy()
    df.columns = [
        "Ablation",
        "Rollout ADE ↓",
        "Rollout FDE ↓",
        "Best Edge F1 ↑",
        "Edge AP ↑",
        "Momentum Drift ↓",
        "Energy Drift ↓",
        "Contact Violation ↓",
    ]

    save_latex(
        df,
        "table6_physics_ablation.tex",
        "Per-term physics ablation for the dynamic PICD model.",
        "tab:physics_ablation",
    )


def plot_oracle_counterfactual_ade():
    path = TABLE_DIR / "table2_oracle_counterfactual.csv"
    df = pd.read_csv(path)

    pivot = df.pivot(index="intervention", columns="model", values="cf_ade")
    ax = pivot.plot(kind="bar", figsize=(7, 4))

    ax.set_ylabel("Counterfactual ADE ↓")
    ax.set_xlabel("Intervention")
    ax.set_title("Oracle Counterfactual Trajectory Error")
    ax.legend(title="Model")
    plt.tight_layout()

    out_png = OUT_FIG_DIR / "fig_oracle_counterfactual_ade.png"
    out_pdf = OUT_FIG_DIR / "fig_oracle_counterfactual_ade.pdf"

    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")


def plot_ood_rollout_ade():
    path = TABLE_DIR / "table5_ood_generalization.csv"
    df = pd.read_csv(path)

    pivot = df.pivot(index="variant", columns="model", values="rollout_ade")
    ax = pivot.plot(kind="bar", figsize=(10, 4))

    ax.set_ylabel("Rollout ADE ↓")
    ax.set_xlabel("OOD Variant")
    ax.set_title("OOD Rollout Generalization")
    ax.legend(title="Model")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    out_png = OUT_FIG_DIR / "fig_ood_rollout_ade.png"
    out_pdf = OUT_FIG_DIR / "fig_ood_rollout_ade.pdf"

    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")


def plot_h3_scatter():
    path = TABLE_DIR / "h3_graph_counterfactual_pairs.csv"
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(5, 4))

    for setting, sub in df.groupby("setting"):
        ax.scatter(sub["best_edge_f1"], sub["cf_ade"], label=setting, alpha=0.8)

    ax.set_xlabel("Best Edge F1 ↑")
    ax.set_ylabel("Counterfactual ADE ↓")
    ax.set_title("Graph Quality vs Counterfactual Error")
    ax.legend(fontsize=7)
    plt.tight_layout()

    out_png = OUT_FIG_DIR / "fig_h3_graph_vs_cf_ade.png"
    out_pdf = OUT_FIG_DIR / "fig_h3_graph_vs_cf_ade.pdf"

    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")


def plot_physics_ablation():
    path = TABLE_DIR / "physics_ablation_table.csv"
    df = pd.read_csv(path)

    df = df.sort_values("rollout_ade")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(df["ablation"], df["rollout_ade"])
    ax.set_ylabel("Rollout ADE ↓")
    ax.set_xlabel("Ablation")
    ax.set_title("Physics Ablation: Rollout ADE")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    out_png = OUT_FIG_DIR / "fig_physics_ablation_rollout_ade.png"
    out_pdf = OUT_FIG_DIR / "fig_physics_ablation_rollout_ade.pdf"

    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")


def main():
    ensure_dirs()

    table_oracle_rollout_graph()
    table_oracle_counterfactual()
    table_visual_bridge()
    table_ood()
    table_h3_correlation()
    table_physics_ablation()

    plot_oracle_counterfactual_ade()
    plot_ood_rollout_ade()
    plot_h3_scatter()
    plot_physics_ablation()

    print("\n[done] paper-ready LaTeX tables and figures generated")


if __name__ == "__main__":
    main()
