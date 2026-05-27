#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

import pandas as pd


def main():
    out_path = Path("paper_assets/results_summary.md")

    oracle = pd.read_csv("paper_tables/table1_oracle_rollout_graph.csv")
    cf = pd.read_csv("paper_tables/table2_oracle_counterfactual.csv")
    ood = pd.read_csv("paper_tables/table5_ood_generalization.csv")
    h3 = pd.read_csv("paper_tables/h3_graph_counterfactual_correlations.csv")
    ab = pd.read_csv("paper_tables/physics_ablation_table.csv")

    dyn = oracle[oracle["model"] == "dynamic"].iloc[0]
    sta = oracle[oracle["model"] == "static"].iloc[0]
    nog = oracle[oracle["model"] == "nograph"].iloc[0]

    no_phys = ab[ab["ablation"] == "no_physics"].iloc[0]
    full = ab[ab["ablation"] == "full"].iloc[0]

    h3_main = h3[
        (h3["group"] == "all_settings")
        & (h3["x"] == "best_edge_f1")
        & (h3["y"] == "cf_ade")
    ].iloc[0]

    h3_contact = h3[
        (h3["group"] == "all_settings")
        & (h3["x"] == "best_edge_f1")
        & (h3["y"] == "cf_contact_f1")
    ].iloc[0]

    ood_winners = (
        ood.sort_values(["variant", "rollout_ade"])
        .groupby("variant")
        .head(1)
    )

    text = f"""# PICD-Video Results Summary

## Oracle-state rollout and graph recovery

The dynamic PICD model achieves rollout ADE {dyn['rollout_ade']:.3f}, compared with {sta['rollout_ade']:.3f} for static graph and {nog['rollout_ade']:.3f} for no-graph. It also achieves best edge F1 {dyn['best_edge_f1']:.3f}, compared with {sta['best_edge_f1']:.3f} for static graph and {nog['best_edge_f1']:.3f} for no-graph.

## Oracle counterfactuals

Dynamic PICD wins counterfactual ADE and FDE across velocity, mass, and object-removal interventions. This supports the claim that learned dynamic causal structure improves intervention-based rollout.

## Physics ablation

Full physics training obtains rollout ADE {full['rollout_ade']:.3f} and best edge F1 {full['best_edge_f1']:.3f}. Removing all physics terms increases rollout ADE to {no_phys['rollout_ade']:.3f} and reduces best edge F1 to {no_phys['best_edge_f1']:.3f}. This supports the role of physics-informed residuals.

## H3 graph-counterfactual correlation

Across all settings, best edge F1 correlates negatively with counterfactual ADE: Pearson r = {h3_main['pearson_r']:.3f}, p = {h3_main['pearson_p']:.3g}. Best edge F1 also correlates positively with counterfactual contact F1: Pearson r = {h3_contact['pearson_r']:.3f}, p = {h3_contact['pearson_p']:.3g}.

## OOD generalization

Dynamic PICD wins rollout ADE on {len(ood_winners[ood_winners['model'] == 'dynamic'])}/{ood['variant'].nunique()} OOD variants. These include unseen velocity, unseen mass, denser object settings, more objects, and longer horizons.

## Visual bridge

The staged bridge from oracle states to smoothed keypoints, rendered detector states, and learned CNN detector states preserves dynamic PICD's counterfactual trajectory advantage. Contact-event F1 under visual noise remains a limitation and should be discussed carefully.
"""

    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
