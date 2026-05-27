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
    table_dir = Path("paper_assets/tables")
    fig_dir = Path("paper_assets/figures")
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    zero_path = Path("outputs_clevrer_route2_transfer/summary_clevrer_route2_transfer.csv")
    ft_path = Path("outputs_clevrer_route2_finetune/summary_clevrer_route2_finetune.csv")

    rows = []

    if zero_path.exists():
        zero = pd.read_csv(zero_path)
        zero["Setting"] = "Zero-shot transfer"
        rows.append(zero)

    if ft_path.exists():
        ft = pd.read_csv(ft_path)
        ft["Setting"] = "CLEVRER fine-tuned"
        rows.append(ft)

    if not rows:
        raise SystemExit("No CLEVRER summary files found.")

    df = pd.concat(rows, ignore_index=True)

    keep = [
        "Setting",
        "model",
        "one_step_ade",
        "rollout_ade",
        "rollout_fde",
        "best_edge_f1",
        "edge_ap",
        "edge_roc_auc",
        "momentum_drift_final",
        "energy_drift_final",
    ]

    df = df[keep].copy()

    df.columns = [
        "Setting",
        "Model",
        "One-step ADE ↓",
        "Rollout ADE ↓",
        "Rollout FDE ↓",
        "Best Edge F1 ↑",
        "Edge AP ↑",
        "Edge ROC-AUC ↑",
        "Momentum Drift ↓",
        "Energy Drift ↓",
    ]

    csv_path = table_dir / "table7_clevrer_route2.csv"
    tex_path = table_dir / "table7_clevrer_route2.tex"

    df.to_csv(csv_path, index=False)

    save_latex(
        df,
        tex_path,
        "CLEVRER Route 2 video-only transfer and fine-tuning results using annotation-free pseudo-state extraction.",
        "tab:clevrer_route2",
    )

    # Plot graph recovery.
    plot_df = df.copy()
    plot_df["name"] = plot_df["Setting"] + " / " + plot_df["Model"]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(plot_df["name"], plot_df["Best Edge F1 ↑"])
    ax.set_ylabel("Best Edge F1 ↑")
    ax.set_title("CLEVRER Route 2 Graph Recovery")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    out_png = fig_dir / "fig_clevrer_route2_best_edge_f1.png"
    out_pdf = fig_dir / "fig_clevrer_route2_best_edge_f1.pdf"

    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    print(f"[saved] {csv_path}")
    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")


if __name__ == "__main__":
    main()
