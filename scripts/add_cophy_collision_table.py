#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

import pandas as pd


def main():
    src = Path("outputs_cophy/collisionCF_4_v2/summary_cophy_collisionCF_4_v2_stable.csv")
    out_dir = Path("paper_assets/tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)

    keep = [
        "setting",
        "model",
        "rollout_ade",
        "rollout_fde",
        "best_edge_f1",
        "edge_ap",
        "edge_roc_auc",
        "edge_positive_rate_true",
    ]

    df = df[keep].copy()
    df.columns = [
        "Setting",
        "Model",
        "Rollout ADE ↓",
        "Rollout FDE ↓",
        "Best Edge F1 ↑",
        "Edge AP ↑",
        "Edge ROC-AUC ↑",
        "True Edge Rate",
    ]

    csv_path = out_dir / "tableS_cophy_collisionCF4_stable.csv"
    tex_path = out_dir / "tableS_cophy_collisionCF4_stable.tex"

    df.to_csv(csv_path, index=False)

    latex = df.to_latex(
        index=False,
        escape=False,
        caption="CoPhy CollisionCF_4 stable external diagnostic evaluation.",
        label="tab:supp_cophy_collisioncf4_stable",
        float_format=lambda x: f"{x:.3f}",
    )

    tex_path.write_text(latex, encoding="utf-8")

    print(f"[saved] {csv_path}")
    print(f"[saved] {tex_path}")


if __name__ == "__main__":
    main()
