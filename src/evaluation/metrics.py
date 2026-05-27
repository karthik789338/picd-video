from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def _flatten_offdiag(
    y_true: np.ndarray,
    y_score: np.ndarray,
):
    assert y_true.shape == y_score.shape

    n = y_true.shape[-1]
    offdiag = ~np.eye(n, dtype=bool)
    mask = np.broadcast_to(offdiag, y_true.shape)

    yt = y_true[mask].astype(np.int32)
    ys = y_score[mask].astype(np.float32)

    return yt, ys


def binary_edge_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    yt, ys = _flatten_offdiag(y_true, y_score)
    yp = (ys >= threshold).astype(np.int32)

    precision, recall, f1, _ = precision_recall_fscore_support(
        yt,
        yp,
        average="binary",
        zero_division=0,
    )

    metrics = {
        "edge_threshold": float(threshold),
        "edge_precision": float(precision),
        "edge_recall": float(recall),
        "edge_f1": float(f1),
        "edge_positive_rate_true": float(yt.mean()) if yt.size else 0.0,
        "edge_positive_rate_pred": float(yp.mean()) if yp.size else 0.0,
    }

    if len(np.unique(yt)) > 1:
        metrics["edge_roc_auc"] = float(roc_auc_score(yt, ys))
        metrics["edge_ap"] = float(average_precision_score(yt, ys))
    else:
        metrics["edge_roc_auc"] = float("nan")
        metrics["edge_ap"] = float("nan")

    return metrics


def best_threshold_edge_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> Dict[str, float]:
    yt, ys = _flatten_offdiag(y_true, y_score)

    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    best = None

    for th in thresholds:
        yp = (ys >= th).astype(np.int32)

        precision, recall, f1, _ = precision_recall_fscore_support(
            yt,
            yp,
            average="binary",
            zero_division=0,
        )

        candidate = {
            "best_edge_threshold": float(th),
            "best_edge_precision": float(precision),
            "best_edge_recall": float(recall),
            "best_edge_f1": float(f1),
            "best_edge_positive_rate_pred": float(yp.mean()) if yp.size else 0.0,
        }

        if best is None or candidate["best_edge_f1"] > best["best_edge_f1"]:
            best = candidate

    return best if best is not None else {
        "best_edge_threshold": 0.5,
        "best_edge_precision": 0.0,
        "best_edge_recall": 0.0,
        "best_edge_f1": 0.0,
        "best_edge_positive_rate_pred": 0.0,
    }


def trajectory_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    pos_mse = np.mean((y_true[..., 0:2] - y_pred[..., 0:2]) ** 2)
    vel_mse = np.mean((y_true[..., 2:4] - y_pred[..., 2:4]) ** 2)

    displacement = np.linalg.norm(
        y_true[..., 0:2] - y_pred[..., 0:2],
        axis=-1,
    )

    ade = np.mean(displacement)
    fde = np.mean(displacement[:, -1])

    return {
        "pos_mse": float(pos_mse),
        "vel_mse": float(vel_mse),
        "ade": float(ade),
        "fde": float(fde),
    }


def physical_consistency_metrics(
    rollout_states: np.ndarray,
    edge_scores: np.ndarray | None = None,
    edge_threshold: float = 0.5,
    contact_margin: float = 0.02,
) -> Dict[str, float]:
    """
    Compute physical consistency diagnostics on predicted rollouts.

    rollout_states: [B, T, N, 6]
    edge_scores:    [B, T-1, N, N]
    """
    pos = rollout_states[..., 0:2]
    vel = rollout_states[..., 2:4]
    mass = rollout_states[..., 4:5]
    radius = rollout_states[..., 5]

    total_momentum = (mass * vel).sum(axis=2)
    momentum_0 = total_momentum[:, 0:1, :]
    momentum_drift = np.linalg.norm(total_momentum - momentum_0, axis=-1)

    kinetic = 0.5 * mass * np.sum(vel ** 2, axis=-1, keepdims=True)
    total_energy = kinetic.sum(axis=2)
    energy_0 = total_energy[:, 0:1, :]
    energy_abs_drift = np.abs(total_energy - energy_0)

    metrics = {
        "rollout_momentum_drift_mean": float(momentum_drift.mean()),
        "rollout_momentum_drift_final": float(momentum_drift[:, -1].mean()),
        "rollout_energy_abs_drift_mean": float(energy_abs_drift.mean()),
        "rollout_energy_abs_drift_final": float(energy_abs_drift[:, -1].mean()),
    }

    if edge_scores is not None:
        pred_edges = edge_scores >= edge_threshold

        pos_t = pos[:, :-1]
        radius_t = radius[:, :-1]

        n = pos_t.shape[2]

        pos_i = pos_t[:, :, :, None, :]
        pos_j = pos_t[:, :, None, :, :]

        dist = np.linalg.norm(pos_i - pos_j, axis=-1)

        r_i = radius_t[:, :, :, None]
        r_j = radius_t[:, :, None, :]

        far = dist > (r_i + r_j + contact_margin)

        offdiag = ~np.eye(n, dtype=bool)
        offdiag = np.broadcast_to(offdiag, pred_edges.shape)

        valid_pred_edges = pred_edges & offdiag
        invalid_far_edges = valid_pred_edges & far

        denom = max(float(valid_pred_edges.sum()), 1.0)

        metrics["graph_contact_violation_rate"] = float(invalid_far_edges.sum() / denom)
        metrics["graph_predicted_edge_rate"] = float(valid_pred_edges.mean())

    return metrics
