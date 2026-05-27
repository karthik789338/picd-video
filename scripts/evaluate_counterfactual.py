#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm

from src.data.dataset import OracleStateDataset
from src.models.picd_dynamics import PICDOracleModel
from src.training.train_utils import get_device
from src.utils.config import ensure_dir, load_config


def resolve_wall_collisions(
    pos: np.ndarray,
    vel: np.ndarray,
    radii: np.ndarray,
    box_size: float,
    active: np.ndarray,
) -> None:
    n = pos.shape[0]

    for i in range(n):
        if not active[i]:
            continue

        for d in range(2):
            if pos[i, d] < radii[i]:
                pos[i, d] = radii[i]
                vel[i, d] = abs(vel[i, d])

            elif pos[i, d] > box_size - radii[i]:
                pos[i, d] = box_size - radii[i]
                vel[i, d] = -abs(vel[i, d])


def resolve_pair_collisions(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    radii: np.ndarray,
    active: np.ndarray,
    contact_margin: float,
) -> np.ndarray:
    n = pos.shape[0]
    edges = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        if not active[i]:
            continue

        for j in range(i + 1, n):
            if not active[j]:
                continue

            delta = pos[j] - pos[i]
            dist = float(np.linalg.norm(delta))
            min_dist = float(radii[i] + radii[j])

            if dist <= min_dist + contact_margin:
                edges[i, j] = 1.0
                edges[j, i] = 1.0

            if dist <= min_dist and dist > 1e-8:
                normal = delta / dist
                rel_vel = vel[j] - vel[i]
                vel_along_normal = float(np.dot(rel_vel, normal))

                if vel_along_normal < 0:
                    restitution = 1.0
                    impulse = -(1.0 + restitution) * vel_along_normal
                    impulse /= (1.0 / masses[i]) + (1.0 / masses[j])
                    impulse_vec = impulse * normal

                    vel[i] -= impulse_vec / masses[i]
                    vel[j] += impulse_vec / masses[j]

                overlap = min_dist - dist
                correction = 0.5 * overlap * normal
                pos[i] -= correction
                pos[j] += correction

    return edges


def apply_intervention_np(
    init_state: np.ndarray,
    intervention: str,
    target_idx: int,
    velocity_scale: float,
    mass_factor: float,
) -> Tuple[np.ndarray, np.ndarray]:
    state = init_state.copy()
    n = state.shape[0]
    active = np.ones((n,), dtype=bool)

    if intervention == "velocity":
        state[target_idx, 2:4] = velocity_scale * state[target_idx, 2:4]

    elif intervention == "mass":
        state[target_idx, 4] = mass_factor * state[target_idx, 4]

    elif intervention == "remove":
        active[target_idx] = False

        # Keep removed object far outside the active physical scene.
        # Metrics ignore it using the active mask.
        state[target_idx, 0:2] = np.array([-10.0, -10.0], dtype=np.float32)
        state[target_idx, 2:4] = 0.0

    else:
        raise ValueError(f"Unknown intervention: {intervention}")

    return state, active


def simulate_ground_truth_counterfactual(
    init_state: np.ndarray,
    steps: int,
    dt: float,
    box_size: float,
    contact_margin: float,
    intervention: str,
    target_idx: int,
    velocity_scale: float,
    mass_factor: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    state, active = apply_intervention_np(
        init_state=init_state,
        intervention=intervention,
        target_idx=target_idx,
        velocity_scale=velocity_scale,
        mass_factor=mass_factor,
    )

    n = state.shape[0]

    pos = state[:, 0:2].copy()
    vel = state[:, 2:4].copy()
    masses = state[:, 4].copy()
    radii = state[:, 5].copy()

    states = np.zeros((steps + 1, n, 6), dtype=np.float32)
    edges = np.zeros((steps, n, n), dtype=np.float32)

    for t in range(steps + 1):
        states[t, :, 0:2] = pos
        states[t, :, 2:4] = vel
        states[t, :, 4] = masses
        states[t, :, 5] = radii

        if t == steps:
            break

        pos = pos + dt * vel

        resolve_wall_collisions(
            pos=pos,
            vel=vel,
            radii=radii,
            box_size=box_size,
            active=active,
        )

        edges[t] = resolve_pair_collisions(
            pos=pos,
            vel=vel,
            masses=masses,
            radii=radii,
            active=active,
            contact_margin=contact_margin,
        )

        resolve_wall_collisions(
            pos=pos,
            vel=vel,
            radii=radii,
            box_size=box_size,
            active=active,
        )

    return states, edges, active


def apply_intervention_torch(
    init_state: torch.Tensor,
    intervention: str,
    target_idx: int,
    velocity_scale: float,
    mass_factor: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    init_state: [1, N, 6]
    """
    state = init_state.clone()
    n = state.shape[1]

    active = torch.ones((1, n), device=state.device, dtype=torch.bool)

    if intervention == "velocity":
        state[:, target_idx, 2:4] = velocity_scale * state[:, target_idx, 2:4]

    elif intervention == "mass":
        state[:, target_idx, 4] = mass_factor * state[:, target_idx, 4]

    elif intervention == "remove":
        active[:, target_idx] = False
        state[:, target_idx, 0:2] = torch.tensor(
            [-10.0, -10.0],
            device=state.device,
            dtype=state.dtype,
        )
        state[:, target_idx, 2:4] = 0.0

    else:
        raise ValueError(f"Unknown intervention: {intervention}")

    return state, active


@torch.no_grad()
def model_counterfactual_rollout(
    model: PICDOracleModel,
    init_state: torch.Tensor,
    steps: int,
    intervention: str,
    target_idx: int,
    velocity_scale: float,
    mass_factor: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        rollout states: [steps+1, N, 6]
        edge scores:    [steps, N, N]
    """
    model.eval()

    cur, active = apply_intervention_torch(
        init_state=init_state,
        intervention=intervention,
        target_idx=target_idx,
        velocity_scale=velocity_scale,
        mass_factor=mass_factor,
    )

    static_ref = cur if model.mode == "static" else None

    states = [cur]
    edge_scores = []

    for _ in range(steps):
        logits = model.infer_edges(cur, static_ref=static_ref)

        if model.mode == "nograph":
            adj_prob = None
            scores = torch.sigmoid(logits)
        else:
            adj_prob = torch.sigmoid(logits)

            # If an object is removed, block all incident edges.
            active_pair = active[:, :, None] & active[:, None, :]
            adj_prob = adj_prob * active_pair.float()
            scores = adj_prob

        nxt = model.dynamics(cur, adj_prob)

        if intervention == "remove":
            # Keep removed object inactive and outside the scene.
            nxt[:, target_idx, 0:2] = cur[:, target_idx, 0:2]
            nxt[:, target_idx, 2:4] = 0.0
            nxt[:, target_idx, 4:6] = cur[:, target_idx, 4:6]

        states.append(nxt)
        edge_scores.append(scores)

        cur = nxt

    return (
        torch.cat(states, dim=0).cpu().numpy(),
        torch.cat(edge_scores, dim=0).cpu().numpy(),
    )


def active_trajectory_metrics(
    true_states: np.ndarray,
    pred_states: np.ndarray,
    active_masks: np.ndarray,
) -> Dict[str, float]:
    """
    true_states:  [S, T, N, 6]
    pred_states:  [S, T, N, 6]
    active_masks: [S, N]

    The active mask is used mainly for remove-object interventions.
    It must be broadcast across the time dimension before indexing.
    """
    pos_diff = true_states[..., 0:2] - pred_states[..., 0:2]
    vel_diff = true_states[..., 2:4] - pred_states[..., 2:4]

    pos_sq = np.sum(pos_diff ** 2, axis=-1)  # [S, T, N]
    vel_sq = np.sum(vel_diff ** 2, axis=-1)  # [S, T, N]

    s, t, n = pos_sq.shape

    active = active_masks[:, None, :]  # [S, 1, N]
    active = np.broadcast_to(active, (s, t, n)).astype(bool)

    pos_mse = pos_sq[active].mean()
    vel_mse = vel_sq[active].mean()

    disp = np.linalg.norm(pos_diff, axis=-1)  # [S, T, N]

    ade = disp[active].mean()

    final_disp = disp[:, -1, :]  # [S, N]
    final_active = active_masks.astype(bool)

    fde = final_disp[final_active].mean()

    return {
        "cf_pos_mse": float(pos_mse),
        "cf_vel_mse": float(vel_mse),
        "cf_ade": float(ade),
        "cf_fde": float(fde),
    }

def contacts_from_states(
    states: np.ndarray,
    contact_margin: float,
) -> np.ndarray:
    """
    states: [S, T, N, 6]
    returns contacts for frames 0..T-2: [S, T-1, N, N]
    """
    pos = states[:, :-1, :, 0:2]
    radius = states[:, :-1, :, 5]

    pos_i = pos[:, :, :, None, :]
    pos_j = pos[:, :, None, :, :]

    dist = np.linalg.norm(pos_i - pos_j, axis=-1)

    r_i = radius[:, :, :, None]
    r_j = radius[:, :, None, :]

    contacts = (dist <= (r_i + r_j + contact_margin)).astype(np.float32)

    n = contacts.shape[-1]
    eye = np.eye(n, dtype=bool)[None, None, :, :]
    contacts[eye.repeat(contacts.shape[0], axis=0).repeat(contacts.shape[1], axis=1)] = 0.0

    return contacts


def temporal_tolerant_binary_metrics(
    true_contacts: np.ndarray,
    pred_contacts: np.ndarray,
    mask: np.ndarray,
    tolerance: int,
) -> Dict[str, float]:
    """
    Temporal tolerant contact metric.

    A predicted contact at time t is counted as correct if a true contact
    exists within [t - tolerance, t + tolerance] for the same sequence/object pair.

    true_contacts: [S, T, N, N]
    pred_contacts: [S, T, N, N]
    mask:          [S, T, N, N]
    """
    assert true_contacts.shape == pred_contacts.shape
    assert true_contacts.shape == mask.shape

    s, t, n, _ = true_contacts.shape

    true_bool = (true_contacts > 0.5) & mask
    pred_bool = (pred_contacts > 0.5) & mask

    true_expanded = np.zeros_like(true_bool, dtype=bool)
    pred_expanded = np.zeros_like(pred_bool, dtype=bool)

    for shift in range(-tolerance, tolerance + 1):
        if shift == 0:
            true_expanded |= true_bool
            pred_expanded |= pred_bool
        elif shift > 0:
            true_expanded[:, shift:] |= true_bool[:, :-shift]
            pred_expanded[:, shift:] |= pred_bool[:, :-shift]
        else:
            k = -shift
            true_expanded[:, :-k] |= true_bool[:, k:]
            pred_expanded[:, :-k] |= pred_bool[:, k:]

    # Precision: predicted contacts that have a nearby true contact.
    tp_precision = (pred_bool & true_expanded).sum()
    pred_total = pred_bool.sum()

    # Recall: true contacts that have a nearby predicted contact.
    tp_recall = (true_bool & pred_expanded).sum()
    true_total = true_bool.sum()

    precision = float(tp_precision / max(pred_total, 1))
    recall = float(tp_recall / max(true_total, 1))

    if precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        f"cf_contact_precision_tol{tolerance}": precision,
        f"cf_contact_recall_tol{tolerance}": recall,
        f"cf_contact_f1_tol{tolerance}": float(f1),
    }


def active_contact_metrics(
    true_states: np.ndarray,
    pred_states: np.ndarray,
    active_masks: np.ndarray,
    contact_margin: float,
) -> Dict[str, float]:
    true_contacts = contacts_from_states(true_states, contact_margin=contact_margin)
    pred_contacts = contacts_from_states(pred_states, contact_margin=contact_margin)

    s, t, n, _ = true_contacts.shape

    offdiag = ~np.eye(n, dtype=bool)
    active_pair = active_masks[:, None, :, None] & active_masks[:, None, None, :]
    active_pair = np.broadcast_to(active_pair, true_contacts.shape)
    offdiag = np.broadcast_to(offdiag, true_contacts.shape)

    mask = active_pair & offdiag

    yt = true_contacts[mask].astype(np.int32)
    yp = pred_contacts[mask].astype(np.int32)

    precision, recall, f1, _ = precision_recall_fscore_support(
        yt,
        yp,
        average="binary",
        zero_division=0,
    )

    metrics = {
        "cf_contact_precision": float(precision),
        "cf_contact_recall": float(recall),
        "cf_contact_f1": float(f1),
        "cf_contact_positive_rate_true": float(yt.mean()) if yt.size else 0.0,
        "cf_contact_positive_rate_pred": float(yp.mean()) if yp.size else 0.0,
    }

    metrics.update(
        temporal_tolerant_binary_metrics(
            true_contacts=true_contacts,
            pred_contacts=pred_contacts,
            mask=mask,
            tolerance=1,
        )
    )

    metrics.update(
        temporal_tolerant_binary_metrics(
            true_contacts=true_contacts,
            pred_contacts=pred_contacts,
            mask=mask,
            tolerance=2,
        )
    )

    return metrics

def load_model(
    cfg: dict,
    model_name: str,
    checkpoint_path: Path,
    device: torch.device,
) -> PICDOracleModel:
    mcfg = cfg["model"]

    model = PICDOracleModel(
        state_dim=int(mcfg["state_dim"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        edge_hidden_dim=int(mcfg["edge_hidden_dim"]),
        message_dim=int(mcfg["message_dim"]),
        dropout=float(mcfg.get("dropout", 0.0)),
        mode=model_name,
    ).to(device)

    ckpt = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"[loaded] {checkpoint_path}")

    return model


def evaluate_intervention(
    model: PICDOracleModel,
    dataset: OracleStateDataset,
    cfg: dict,
    device: torch.device,
    intervention: str,
    num_samples: int,
    velocity_scale: float,
    mass_factor: float,
) -> Dict[str, float]:
    data_cfg = cfg["data"]

    steps = int(cfg["evaluation"].get("rollout_steps", data_cfg["sequence_length"] - 1))
    steps = min(steps, int(data_cfg["sequence_length"]) - 1)

    dt = float(data_cfg["dt"])
    box_size = float(data_cfg["box_size"])

    contact_margin = float(
        cfg.get("physics", {}).get(
            "contact_margin",
            data_cfg.get("contact_margin", 0.005),
        )
    )

    total = min(num_samples, len(dataset))

    true_all = []
    pred_all = []
    active_all = []

    for idx in tqdm(range(total), desc=f"cf-{intervention}", leave=False):
        sample = dataset[idx]
        init_state_np = sample["states"][0].numpy().astype(np.float32)

        n = init_state_np.shape[0]
        target_idx = idx % n

        true_states, _, active = simulate_ground_truth_counterfactual(
            init_state=init_state_np,
            steps=steps,
            dt=dt,
            box_size=box_size,
            contact_margin=contact_margin,
            intervention=intervention,
            target_idx=target_idx,
            velocity_scale=velocity_scale,
            mass_factor=mass_factor,
        )

        init_state_torch = torch.from_numpy(init_state_np).float().unsqueeze(0).to(device)

        pred_states, _ = model_counterfactual_rollout(
            model=model,
            init_state=init_state_torch,
            steps=steps,
            intervention=intervention,
            target_idx=target_idx,
            velocity_scale=velocity_scale,
            mass_factor=mass_factor,
        )

        true_all.append(true_states)
        pred_all.append(pred_states)
        active_all.append(active)

    true_all = np.stack(true_all, axis=0)
    pred_all = np.stack(pred_all, axis=0)
    active_all = np.stack(active_all, axis=0)

    traj = active_trajectory_metrics(
        true_states=true_all,
        pred_states=pred_all,
        active_masks=active_all,
    )

    contacts = active_contact_metrics(
        true_states=true_all,
        pred_states=pred_all,
        active_masks=active_all,
        contact_margin=contact_margin,
    )

    return {
        **traj,
        **contacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--model",
        choices=["dynamic", "static", "nograph"],
        required=True,
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num_samples", type=int, default=300)
    parser.add_argument("--interventions", default="velocity,mass,remove")
    parser.add_argument("--velocity_scale", type=float, default=1.5)
    parser.add_argument("--mass_factor", type=float, default=2.0)
    args = parser.parse_args()

    cfg = load_config(args.config)

    device = get_device(cfg["training"].get("device", "auto"))
    print(f"[device] {device}")

    if args.checkpoint is None:
        checkpoint = Path(cfg["training"]["checkpoint_dir"]) / f"{args.model}_best.pt"
    else:
        checkpoint = Path(args.checkpoint)

    dataset = OracleStateDataset(
        str(Path(cfg["data"]["out_dir"]) / f"{args.split}.npz")
    )

    model = load_model(
        cfg=cfg,
        model_name=args.model,
        checkpoint_path=checkpoint,
        device=device,
    )

    interventions = [
        x.strip()
        for x in args.interventions.split(",")
        if x.strip()
    ]

    results = {
        "model": args.model,
        "split": args.split,
        "checkpoint": str(checkpoint),
        "num_samples": min(args.num_samples, len(dataset)),
        "velocity_scale": args.velocity_scale,
        "mass_factor": args.mass_factor,
        "interventions": {},
    }

    for intervention in interventions:
        metrics = evaluate_intervention(
            model=model,
            dataset=dataset,
            cfg=cfg,
            device=device,
            intervention=intervention,
            num_samples=args.num_samples,
            velocity_scale=args.velocity_scale,
            mass_factor=args.mass_factor,
        )

        results["interventions"][intervention] = metrics

    out_dir = Path("outputs_phase3_counterfactual")
    ensure_dir(str(out_dir))

    out_path = out_dir / f"counterfactual_{args.model}_{args.split}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
