#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def save_latex(df: pd.DataFrame, out_path: Path, caption: str, label: str):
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


def main():
    src = Path("outputs_cophy/ballsCF_9_v2/stable/summary_cophy_ballsCF_9_v2_stable.csv")

    if not src.exists():
        raise SystemExit(f"Missing {src}")

    table_dir = Path("paper_assets/tables")
    fig_dir = Path("paper_assets/figures")
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)

    keep = [
        "setting",
        "model",
        "rollout_ade",
        "rollout_fde",
        "best_edge_f1",
        "edge_f1",
        "edge_ap",
        "edge_roc_auc",
        "edge_positive_rate_true",
        "edge_positive_rate_pred",
    ]

    out_df = df[keep].copy()

    out_df.columns = [
        "Setting",
        "Model",
        "Rollout ADE ↓",
        "Rollout FDE ↓",
        "Best Edge F1 ↑",
        "Edge F1 ↑",
        "Edge AP ↑",
        "Edge ROC-AUC ↑",
        "True Edge Rate",
        "Pred Edge Rate",
    ]

    csv_path = table_dir / "table8_cophy_ballsCF9_stable.csv"
    tex_path = table_dir / "table8_cophy_ballsCF9_stable.tex"

    out_df.to_csv(csv_path, index=False)

    save_latex(
        out_df,
        tex_path,
        "CoPhy BallsCF_9 stable evaluation using sparse event-style pseudo-edges.",
        "tab:cophy_ballsCF9_stable",
    )

    # Plot 1: rollout ADE
    pivot_ade = df.pivot(index="setting", columns="model", values="rollout_ade")
    ax = pivot_ade.plot(kind="bar", figsize=(7, 4))
    ax.set_ylabel("Rollout ADE ↓")
    ax.set_xlabel("CoPhy setting")
    ax.set_title("CoPhy BallsCF_9 Stable Rollout")
    ax.legend(title="Model")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    out_png = fig_dir / "fig_cophy_ballsCF9_rollout_ade.png"
    out_pdf = fig_dir / "fig_cophy_ballsCF9_rollout_ade.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")

    # Plot 2: best edge F1
    pivot_f1 = df.pivot(index="setting", columns="model", values="best_edge_f1")
    ax = pivot_f1.plot(kind="bar", figsize=(7, 4))
    ax.set_ylabel("Best Edge F1 ↑")
    ax.set_xlabel("CoPhy setting")
    ax.set_title("CoPhy BallsCF_9 Sparse Event Graph Recovery")
    ax.legend(title="Model")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    out_png = fig_dir / "fig_cophy_ballsCF9_best_edge_f1.png"
    out_pdf = fig_dir / "fig_cophy_ballsCF9_best_edge_f1.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")

    print(f"[saved] {csv_path}")
    print(f"[saved] {tex_path}")


if __name__ == "__main__":
    main()
