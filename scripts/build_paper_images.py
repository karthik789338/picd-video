#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


OUT_DIR = Path("paper/images")
PAPER_TABLES = Path("paper_tables")


def ensure_out_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name: str) -> None:
    png = OUT_DIR / f"{name}.png"
    pdf = OUT_DIR / f"{name}.pdf"

    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[saved] {png}")
    print(f"[saved] {pdf}")


def load_csv(path: str | Path) -> Optional[pd.DataFrame]:
    path = Path(path)
    if not path.exists():
        print(f"[missing] {path}")
        return None
    return pd.read_csv(path)


def load_json(path: str | Path) -> Optional[dict]:
    path = Path(path)
    if not path.exists():
        print(f"[missing] {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def model_order(df: pd.DataFrame, col: str = "model") -> pd.DataFrame:
    order = {
        "dynamic": 0,
        "static": 1,
        "nograph": 2,
        "cpm_gru": 3,
        "cpm_gru_zeroshot": 4,
        "cpm_gru_finetuned": 5,
    }
    return df.sort_values(col, key=lambda x: x.map(order).fillna(99))


def pretty_setting(s: str) -> str:
    mapping = {
        "oracle": "Oracle",
        "smoothed_keypoint": "Smoothed KP",
        "rendered_detector": "Rendered",
        "cnn_detector": "CNN",
        "heatmap_detector": "Heatmap",
        "savi_hinted": "SAVi-v1",
        "savi_hinted_v2": "SAVi-v2",
        "Smoothed keypoint": "Smoothed KP",
        "Rendered detector": "Rendered",
        "CNN detector": "CNN",
        "Heatmap detector": "Heatmap",
    }
    return mapping.get(str(s), str(s).replace("_", " ").title())


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.08,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="right",
    )


# ---------------------------------------------------------------------
# Figure 1: Method overview
# ---------------------------------------------------------------------

def draw_box(ax, xy, width, height, text, fc="#f7f7f7", ec="#222222", fontsize=9):
    x, y = xy
    rect = plt.Rectangle(
        (x, y),
        width,
        height,
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.4,
        zorder=2,
    )
    ax.add_patch(rect)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        zorder=3,
        wrap=True,
    )


def draw_arrow(ax, start, end, text: str = "", fontsize: int = 8):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="->", linewidth=1.5, color="#222222"),
        zorder=1,
    )
    if text:
        ax.text(
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2 + 0.05,
            text,
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def fig1_method_overview() -> None:
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    ax.text(
        6.5,
        4.05,
        "PICD-Video: Physics-Informed Dynamic Causal Discovery from Physical Video",
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
    )

    y = 2.2
    w = 1.65
    h = 0.95

    boxes = [
        ((0.35, y), "Input\nvideo / object states", "#eef5ff"),
        ((2.45, y), "Object-state\nencoder\noracle / KP / CNN", "#f1f8e9"),
        ((4.55, y), "Lagged dynamic\ninteraction graph\n$G_t$", "#fff3e0"),
        ((6.65, y), "Physics-informed\ndynamics\ncontact + momentum", "#fce4ec"),
        ((8.75, y), "Counterfactual\nintervention\nvelocity / mass / remove", "#ede7f6"),
        ((10.85, y), "Outputs\nrollout + graph\n+ CF prediction", "#e0f2f1"),
    ]

    for xy, text, color in boxes:
        draw_box(ax, xy, w, h, text, fc=color)

    for x1, x2 in [(2.0, 2.45), (4.1, 4.55), (6.2, 6.65), (8.3, 8.75), (10.4, 10.85)]:
        draw_arrow(ax, (x1, y + h / 2), (x2, y + h / 2))

    draw_box(ax, (4.35, 0.75), 2.1, 0.75, "Graph sparsity\n+ contact consistency", fc="#fffde7", fontsize=8)
    draw_box(ax, (6.75, 0.75), 2.1, 0.75, "Physics residuals\nmomentum / energy / action-reaction", fc="#fffde7", fontsize=8)
    draw_box(ax, (9.15, 0.75), 2.1, 0.75, "Evaluation\nADE/FDE + Edge F1/AP + CF metrics", fc="#fffde7", fontsize=8)

    draw_arrow(ax, (5.4, 1.5), (5.4, 2.2))
    draw_arrow(ax, (7.8, 1.5), (7.8, 2.2))
    draw_arrow(ax, (10.2, 1.5), (10.2, 2.2))

    ax.text(
        6.5,
        0.15,
        "Core idea: infer time-varying lagged causal edges and use them for physically grounded counterfactual rollouts.",
        ha="center",
        va="bottom",
        fontsize=9,
    )

    save_fig(fig, "fig1_method_overview")


# ---------------------------------------------------------------------
# Figure 2: Dynamic graph over time
# ---------------------------------------------------------------------

def find_dynamic_graph_example(states: np.ndarray, edges: np.ndarray):
    best = None
    best_score = -1

    for s in range(states.shape[0]):
        edge_counts = edges[s].sum(axis=(1, 2))
        if edge_counts.max() <= 0:
            continue

        active_steps = np.where(edge_counts > 0)[0]
        center = int(active_steps[len(active_steps) // 2])
        lo = max(0, center - 2)
        hi = min(states.shape[1] - 2, center + 2)

        window_counts = edge_counts[lo:hi + 1]
        transitions = np.abs(np.diff(window_counts)).sum()
        score = transitions + window_counts.max()

        if score > best_score:
            best_score = score
            best = (s, center)

    if best is None:
        return 0, min(2, states.shape[1] - 2)

    return best


def plot_state_graph_panel(ax, state_t: np.ndarray, edge_t: np.ndarray, title: str):
    pos = state_t[:, 0:2]
    n = pos.shape[0]

    ax.scatter(pos[:, 0], pos[:, 1], s=190, edgecolors="black", linewidths=1.2, zorder=3)

    for i in range(n):
        ax.text(
            pos[i, 0],
            pos[i, 1],
            str(i),
            ha="center",
            va="center",
            fontsize=8,
            color="white",
            fontweight="bold",
            zorder=4,
        )

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if edge_t[i, j] > 0:
                ax.plot(
                    [pos[i, 0], pos[j, 0]],
                    [pos[i, 1], pos[j, 1]],
                    linewidth=2.5,
                    alpha=0.85,
                    zorder=2,
                )

    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(True, linewidth=0.3, alpha=0.4)


def fig2_dynamic_graph_over_time() -> None:
    path = Path("data/processed/synthetic_oracle/test.npz")
    if not path.exists():
        path = Path("data/processed/cophy/collisionCF_4_v2/test.npz")

    if not path.exists():
        print("[skip] Figure 2: no suitable states file found.")
        return

    data = np.load(path)
    states = data["states"].astype(np.float32)
    edges = data["edges"].astype(np.float32)

    sample_idx, center_t = find_dynamic_graph_example(states, edges)

    timesteps = [
        max(0, center_t - 2),
        max(0, center_t - 1),
        center_t,
        min(states.shape[1] - 2, center_t + 1),
        min(states.shape[1] - 2, center_t + 2),
    ]

    fig, axes = plt.subplots(1, len(timesteps), figsize=(13, 2.8))

    for ax, t in zip(axes, timesteps):
        plot_state_graph_panel(
            ax,
            states[sample_idx, t],
            edges[sample_idx, t],
            title=f"t={t}",
        )

    fig.suptitle(
        "Dynamic interaction graph over time: edges activate near contact and disappear after separation",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    save_fig(fig, "fig2_dynamic_graph_over_time")


# ---------------------------------------------------------------------
# Figure 3: Counterfactual rollout examples
# ---------------------------------------------------------------------

def try_import_torch_models():
    try:
        import torch
        from src.models.picd_dynamics import PICDOracleModel
        from src.utils.config import load_config
        from src.training.train_utils import get_device
        return torch, PICDOracleModel, load_config, get_device
    except Exception as e:
        print(f"[warn] could not import torch/PICD model: {e}")
        return None, None, None, None


def load_picd_model(model_name: str, cfg_path: str, ckpt_path: str):
    torch, PICDOracleModel, load_config, get_device = try_import_torch_models()
    if torch is None:
        return None, None, None

    cfg = load_config(cfg_path)
    device = get_device(cfg["training"].get("device", "auto"))

    mcfg = cfg["model"]
    model = PICDOracleModel(
        state_dim=int(mcfg["state_dim"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        edge_hidden_dim=int(mcfg["edge_hidden_dim"]),
        message_dim=int(mcfg["message_dim"]),
        dropout=float(mcfg.get("dropout", 0.0)),
        mode=model_name,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return model, cfg, device


def rollout_picd(model, init_state_np: np.ndarray, steps: int, device):
    torch, *_ = try_import_torch_models()
    if torch is None:
        return None

    with torch.no_grad():
        x0 = torch.from_numpy(init_state_np[None]).float().to(device)
        states, _ = model.rollout(x0, steps=steps)
        return states[0].detach().cpu().numpy()


def pick_clean_sample_for_counterfactual(states: np.ndarray, edges: np.ndarray) -> int:
    scores = edges.sum(axis=(1, 2, 3))
    if scores.max() > 0:
        return int(np.argmax(scores))
    return 0


def apply_intervention(init: np.ndarray, kind: str) -> np.ndarray:
    x = init.copy()

    if kind == "velocity":
        x[0, 2:4] *= 1.75
    elif kind == "mass":
        x[0, 4] *= 2.0
    elif kind == "remove":
        x[0, 2:4] = 0.0
        x[0, 4] = 0.05
        x[0, 5] = 0.005

    return x


def plot_trajectories(ax, rollouts: dict, title: str, removed_object: Optional[int] = None):
    for model_name, states in rollouts.items():
        if states is None:
            continue

        n = states.shape[1]
        for obj in range(n):
            if removed_object is not None and obj == removed_object:
                continue

            pos = states[:, obj, 0:2]
            label = model_name if obj == 0 else None

            ax.plot(
                pos[:, 0],
                pos[:, 1],
                marker="o",
                markersize=2,
                linewidth=1.4,
                label=label,
                alpha=0.9,
            )
            ax.scatter(pos[0, 0], pos[0, 1], s=30, marker="s")
            ax.scatter(pos[-1, 0], pos[-1, 1], s=30, marker="x")

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.grid(True, linewidth=0.3, alpha=0.4)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def fig3_counterfactual_examples() -> None:
    cfg_path = "configs/synthetic_phase2_physics.yaml"

    ckpts = {
        "Dynamic": "checkpoints_phase2_physics/dynamic_best.pt",
        "Static": "checkpoints_phase2_physics/static_best.pt",
        "No-graph": "checkpoints_phase2_physics/nograph_best.pt",
    }

    if not Path(cfg_path).exists():
        print("[skip] Figure 3: missing config.")
        return

    if not all(Path(p).exists() for p in ckpts.values()):
        print("[skip] Figure 3: missing one or more checkpoints.")
        return

    data_path = Path("data/processed/synthetic_oracle/test.npz")
    if not data_path.exists():
        print("[skip] Figure 3: missing synthetic oracle test data.")
        return

    data = np.load(data_path)
    states = data["states"].astype(np.float32)
    edges = data["edges"].astype(np.float32)

    sample_idx = pick_clean_sample_for_counterfactual(states, edges)
    init = states[sample_idx, 0]
    factual = states[sample_idx, :40]

    loaded = {}
    cfg = None
    device = None

    for model_key, ckpt in ckpts.items():
        mode = model_key.lower().replace("-", "")
        if model_key == "No-graph":
            mode = "nograph"

        model, cfg, device = load_picd_model(mode, cfg_path, ckpt)
        loaded[model_key] = model

    if cfg is None:
        print("[skip] Figure 3: could not load models.")
        return

    steps = min(39, factual.shape[0] - 1)
    interventions = ["velocity", "mass", "remove"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))

    for ax, kind in zip(axes, interventions):
        init_cf = apply_intervention(init, kind)

        rollouts = {}
        for model_key, model in loaded.items():
            rollouts[model_key] = rollout_picd(model, init_cf, steps=steps, device=device)

        removed_object = 0 if kind == "remove" else None

        plot_trajectories(
            ax,
            rollouts=rollouts,
            title=f"{kind.title()} intervention",
            removed_object=removed_object,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)

    fig.suptitle(
        "Oracle counterfactual rollout examples under velocity, mass, and object-removal interventions",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )

    fig.text(
        0.5,
        -0.03,
        "Squares mark initial positions; crosses mark final positions. Remove-object case hides the removed object trajectory.",
        ha="center",
        fontsize=8,
    )

    save_fig(fig, "fig3_counterfactual_rollout_examples")


# ---------------------------------------------------------------------
# Figure 4: OOD bar chart
# ---------------------------------------------------------------------

def fig4_ood_rollout_ade() -> None:
    df = load_csv(PAPER_TABLES / "table5_ood_generalization.csv")
    if df is None:
        return

    keep = df[["variant", "model", "rollout_ade"]].copy()
    keep["variant"] = keep["variant"].str.replace("ood_", "", regex=False).str.replace("_", "\n")
    keep = model_order(keep)

    pivot = keep.pivot(index="variant", columns="model", values="rollout_ade")
    ordered_cols = [c for c in ["dynamic", "static", "nograph"] if c in pivot.columns]
    pivot = pivot[ordered_cols]

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    pivot.plot(kind="bar", ax=ax, width=0.78)

    ax.set_title("OOD rollout generalization across unseen physical regimes", fontsize=13, fontweight="bold")
    ax.set_ylabel("Rollout ADE ↓")
    ax.set_xlabel("")
    ax.legend(title="Model", frameon=False)
    ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    ax.tick_params(axis="x", rotation=0)

    save_fig(fig, "fig4_ood_rollout_ade")


# ---------------------------------------------------------------------
# Figure 5: H3 graph-counterfactual scatter
# ---------------------------------------------------------------------

def fit_line(x: np.ndarray, y: np.ndarray):
    if len(x) < 2:
        return None
    coeff = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ys = coeff[0] * xs + coeff[1]
    return xs, ys


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def fig5_h3_scatter() -> None:
    df = load_csv(PAPER_TABLES / "h3_graph_counterfactual_pairs.csv")
    if df is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Panel A: Best Edge F1 vs CF ADE.
    ax = axes[0]
    sub = df[["setting", "best_edge_f1", "cf_ade"]].dropna()

    for setting, g in sub.groupby("setting"):
        ax.scatter(
            g["best_edge_f1"],
            g["cf_ade"],
            s=55,
            alpha=0.85,
            label=pretty_setting(setting),
        )

    x = sub["best_edge_f1"].to_numpy()
    y = sub["cf_ade"].to_numpy()
    line = fit_line(x, y)
    r = pearson_corr(x, y)

    if line is not None:
        ax.plot(line[0], line[1], linewidth=1.8, linestyle="--")

    ax.set_xlabel("Best Edge F1 ↑")
    ax.set_ylabel("Counterfactual ADE ↓")
    ax.set_title(f"Graph quality vs CF trajectory error\nPearson r={r:.3f}", fontsize=11)
    ax.grid(True, linewidth=0.3, alpha=0.5)
    add_panel_label(ax, "(a)")

    # Panel B: Edge AP vs CF Contact F1.
    ax = axes[1]
    sub = df[["setting", "edge_ap", "cf_contact_f1"]].dropna()

    for setting, g in sub.groupby("setting"):
        ax.scatter(
            g["edge_ap"],
            g["cf_contact_f1"],
            s=55,
            alpha=0.85,
            label=pretty_setting(setting),
        )

    x = sub["edge_ap"].to_numpy()
    y = sub["cf_contact_f1"].to_numpy()
    line = fit_line(x, y)
    r = pearson_corr(x, y)

    if line is not None:
        ax.plot(line[0], line[1], linewidth=1.8, linestyle="--")

    ax.set_xlabel("Edge AP ↑")
    ax.set_ylabel("Counterfactual Contact F1 ↑")
    ax.set_title(f"Graph quality vs CF event quality\nPearson r={r:.3f}", fontsize=11)
    ax.grid(True, linewidth=0.3, alpha=0.5)
    add_panel_label(ax, "(b)")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8)

    fig.suptitle(
        "H3: better graph recovery correlates with better counterfactual quality",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.subplots_adjust(bottom=0.23)

    save_fig(fig, "fig5_h3_graph_counterfactual_scatter")


# ---------------------------------------------------------------------
# Figure 6: Visual bridge degradation
# ---------------------------------------------------------------------

def normalize_visual_name(s: str) -> str:
    s = str(s).lower().replace(" ", "_")
    mapping = {
        "smoothed_keypoint": "Smoothed KP",
        "rendered_detector": "Rendered",
        "cnn_detector": "CNN",
        "heatmap_detector": "Heatmap",
        "savi_hinted": "SAVi-v1",
        "savi_hinted_v2": "SAVi-v2",
    }
    return mapping.get(s, pretty_setting(s))


def fig6_visual_bridge_degradation() -> None:
    state_path = PAPER_TABLES / "visual_state_quality_after_savi_v2.csv"
    if not state_path.exists():
        state_path = PAPER_TABLES / "visual_state_quality.csv"

    state_df = load_csv(state_path)
    if state_df is None:
        return

    cf_df = load_csv(PAPER_TABLES / "table4_visual_bridge_counterfactual.csv")

    order = [
        "Smoothed KP",
        "Rendered",
        "CNN",
        "Heatmap",
        "SAVi-v1",
        "SAVi-v2",
    ]

    state_df = state_df.copy()
    state_df["label"] = state_df["setting"].apply(normalize_visual_name)
    state_df["order"] = state_df["label"].map({k: i for i, k in enumerate(order)}).fillna(99)
    state_df = state_df.sort_values("order")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    # Panel A: visual state error.
    ax = axes[0]
    ax.plot(
        state_df["label"],
        state_df["pos_ade"],
        marker="o",
        linewidth=2.0,
    )
    ax.set_ylabel("Position ADE ↓")
    ax.set_title("Visual state quality degradation", fontsize=11)
    ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    ax.tick_params(axis="x", rotation=25)
    add_panel_label(ax, "(a)")

    # Panel B: dynamic counterfactual ADE by visual source.
    ax = axes[1]

    if cf_df is not None:
        cf = cf_df.copy()
        cf = cf[cf["model"] == "dynamic"].copy()
        cf["label"] = cf["setting"].apply(lambda x: normalize_visual_name(str(x)))
        grouped = cf.groupby("label")["cf_ade"].mean().reset_index()
        grouped["order"] = grouped["label"].map({k: i for i, k in enumerate(order)}).fillna(99)
        grouped = grouped.sort_values("order")

        ax.plot(grouped["label"], grouped["cf_ade"], marker="o", linewidth=2.0)
        ax.set_ylabel("Mean dynamic CF ADE ↓")
        ax.set_title("Counterfactual degradation through visual bridge", fontsize=11)
        ax.grid(axis="y", linewidth=0.3, alpha=0.5)
        ax.tick_params(axis="x", rotation=25)
    else:
        ax.text(0.5, 0.5, "Missing visual CF table", ha="center", va="center")
        ax.axis("off")

    add_panel_label(ax, "(b)")

    fig.suptitle(
        "Visual bridge: accurate state extraction preserves PICD counterfactual performance; SAVi variants drift",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )

    save_fig(fig, "fig6_visual_bridge_degradation")


# ---------------------------------------------------------------------
# Figure 7: Failure cases
# ---------------------------------------------------------------------

def fig7_failure_cases() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    # Panel A: SAVi drift vs CNN.
    state_path = PAPER_TABLES / "visual_state_quality_after_savi_v2.csv"
    if not state_path.exists():
        state_path = PAPER_TABLES / "visual_state_quality.csv"

    state_df = load_csv(state_path)
    ax = axes[0]

    if state_df is not None:
        sub = state_df[state_df["setting"].isin(["cnn_detector", "savi_hinted", "savi_hinted_v2"])].copy()
        sub["label"] = sub["setting"].apply(normalize_visual_name)
        ax.bar(sub["label"], sub["pos_fde"])
        ax.set_ylabel("Position FDE ↓")
        ax.set_title("SAVi drift failure")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    else:
        ax.text(0.5, 0.5, "Missing visual state table", ha="center", va="center")
        ax.axis("off")

    add_panel_label(ax, "(a)")

    # Panel B: CoPhy smooth trajectory limitation.
    ax = axes[1]
    cophy_path = Path("outputs_cophy/collisionCF_4_v2/summary_cophy_collisionCF_4_v2_stable.csv")

    if cophy_path.exists():
        df = pd.read_csv(cophy_path)
        sub = df[df["setting"] == "CD counterfactual rollout"].copy()
        sub = model_order(sub)
        ax.bar(sub["model"], sub["rollout_ade"])
        ax.set_ylabel("CD Rollout ADE ↓")
        ax.set_title("CoPhy: smooth trajectory favors no-graph")
        ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    else:
        ax.text(0.5, 0.5, "Missing CoPhy stable summary", ha="center", va="center")
        ax.axis("off")

    add_panel_label(ax, "(b)")

    # Panel C: Contact F1 under visual noise.
    ax = axes[2]
    cnn_cf = Path("outputs_phase5_cnn_detector_counterfactual/summary_phase5_cnn_detector_counterfactual.csv")

    if cnn_cf.exists():
        df = pd.read_csv(cnn_cf)
        sub = df.groupby("model")["cf_contact_f1"].mean().reset_index()
        sub = model_order(sub)
        ax.bar(sub["model"], sub["cf_contact_f1"])
        ax.set_ylabel("Mean Contact F1 ↑")
        ax.set_title("Visual contact-event noise")
        ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    else:
        ax.text(0.5, 0.5, "Missing CNN CF summary", ha="center", va="center")
        ax.axis("off")

    add_panel_label(ax, "(c)")

    fig.suptitle(
        "Representative failure modes and limitations",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )

    save_fig(fig, "fig7_failure_cases")


# ---------------------------------------------------------------------
# Supplementary support figures
# ---------------------------------------------------------------------

def figS_physics_ablation() -> None:
    df = load_csv(PAPER_TABLES / "physics_ablation_table.csv")
    if df is None:
        return

    df = df.sort_values("rollout_ade")

    fig, ax = plt.subplots(figsize=(9.5, 4))
    ax.bar(df["ablation"], df["rollout_ade"])
    ax.set_title("Physics ablation: rollout ADE", fontsize=13, fontweight="bold")
    ax.set_ylabel("Rollout ADE ↓")
    ax.set_xlabel("")
    ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    ax.tick_params(axis="x", rotation=35)

    save_fig(fig, "figS_physics_ablation_rollout_ade")


def figS_cpm_baseline() -> None:
    df = load_csv(PAPER_TABLES / "cpm_comparison_table.csv")
    if df is None:
        return

    sub = df[(df["setting"] == "synthetic_oracle") & (df["eval_type"] == "normal_rollout")].copy()
    if sub.empty:
        print("[skip] CPM figure: no synthetic oracle rows found.")
        return

    sub = sub.sort_values("rollout_ade")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(sub["model"], sub["rollout_ade"])
    ax.set_title("Synthetic oracle: PICD vs CPM-style recurrent baseline", fontsize=12, fontweight="bold")
    ax.set_ylabel("Rollout ADE ↓")
    ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    ax.tick_params(axis="x", rotation=20)

    save_fig(fig, "figS_cpm_baseline_synthetic")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig", default="all", help="all, 1,2,3,4,5,6,7,supp")
    args = parser.parse_args()

    ensure_out_dir()

    todo = str(args.fig).lower()

    if todo in ["all", "1"]:
        fig1_method_overview()

    if todo in ["all", "2"]:
        fig2_dynamic_graph_over_time()

    if todo in ["all", "3"]:
        fig3_counterfactual_examples()

    if todo in ["all", "4"]:
        fig4_ood_rollout_ade()

    if todo in ["all", "5"]:
        fig5_h3_scatter()

    if todo in ["all", "6"]:
        fig6_visual_bridge_degradation()

    if todo in ["all", "7"]:
        fig7_failure_cases()

    if todo in ["all", "supp"]:
        figS_physics_ablation()
        figS_cpm_baseline()

    print(f"\n[done] images written to {OUT_DIR}")


if __name__ == "__main__":
    main()
