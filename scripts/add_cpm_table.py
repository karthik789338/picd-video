#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

import pandas as pd


def main():
    src = Path("paper_tables/cpm_comparison_table.csv")
    out_dir = Path("paper_assets/tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)

    keep = [
        "setting",
        "eval_type",
        "model",
        "rollout_ade",
        "rollout_fde",
        "best_edge_f1",
        "edge_ap",
        "edge_roc_auc",
        "notes",
    ]

    df = df[keep].copy()

    df.columns = [
        "Setting",
        "Eval Type",
        "Model",
        "Rollout ADE ↓",
        "Rollout FDE ↓",
        "Best Edge F1 ↑",
        "Edge AP ↑",
        "Edge ROC-AUC ↑",
        "Notes",
    ]

    csv_path = out_dir / "table9_cpm_baseline.csv"
    tex_path = out_dir / "table9_cpm_baseline.tex"

    df.to_csv(csv_path, index=False)

    latex = df.to_latex(
        index=False,
        escape=False,
        caption="Comparison with CPM-style latent recurrent dynamics baseline.",
        label="tab:cpm_baseline",
        float_format=lambda x: f"{x:.3f}",
    )

    tex_path.write_text(latex, encoding="utf-8")

    print(f"[saved] {csv_path}")
    print(f"[saved] {tex_path}")


if __name__ == "__main__":
    main()
