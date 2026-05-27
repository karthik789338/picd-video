from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def _offdiag_mask(n: int, device: torch.device) -> torch.Tensor:
    return ~torch.eye(n, device=device, dtype=torch.bool)


def compute_physics_losses(
    states: torch.Tensor,
    pred_next: torch.Tensor,
    edge_logits: torch.Tensor,
    contact_margin: float = 0.02,
) -> Dict[str, torch.Tensor]:
    """
    Physics-informed residual losses for oracle-state PICD.

    states:      [B, T, N, 6]
    pred_next:   [B, T-1, N, 6]
    edge_logits: [B, T-1, N, N]

    State dimensions:
        0: x
        1: y
        2: vx
        3: vy
        4: mass
        5: radius
    """
    cur = states[:, :-1]
    edge_prob = torch.sigmoid(edge_logits)

    b, t, n, _ = cur.shape
    device = cur.device

    offdiag = _offdiag_mask(n, device)[None, None, :, :].float()

    pos = cur[..., 0:2]
    vel_cur = cur[..., 2:4]
    vel_pred = pred_next[..., 2:4]
    mass = cur[..., 4:5]
    radius = cur[..., 5]

    # ------------------------------------------------------------
    # 1. Contact consistency:
    # Penalize high edges between objects that are physically far apart.
    # ------------------------------------------------------------
    pos_i = pos[:, :, :, None, :]
    pos_j = pos[:, :, None, :, :]

    dist = torch.norm(pos_i - pos_j, dim=-1)

    r_i = radius[:, :, :, None]
    r_j = radius[:, :, None, :]

    contact_limit = r_i + r_j + float(contact_margin)
    far_mask = (dist > contact_limit).float() * offdiag

    contact_consistency = (edge_prob * far_mask).sum() / far_mask.sum().clamp_min(1.0)

    # ------------------------------------------------------------
    # 2. Temporal smoothness:
    # Dynamic graph should not flicker wildly frame to frame.
    # ------------------------------------------------------------
    if edge_prob.shape[1] > 1:
        smooth_diff = torch.abs(edge_prob[:, 1:] - edge_prob[:, :-1])
        smooth_mask = offdiag[:, :, :, :].expand_as(smooth_diff)
        temporal_smoothness = (smooth_diff * smooth_mask).sum() / smooth_mask.sum().clamp_min(1.0)
    else:
        temporal_smoothness = torch.zeros((), device=device)

    # ------------------------------------------------------------
    # 3. Momentum drift:
    # For closed pairwise collisions, total momentum should not drift too much.
    # This is a soft residual, not a hard assumption.
    # ------------------------------------------------------------
    momentum_cur = (mass * vel_cur).sum(dim=2)
    momentum_pred = (mass * vel_pred).sum(dim=2)

    momentum_drift = ((momentum_pred - momentum_cur) ** 2).sum(dim=-1).mean()

    # ------------------------------------------------------------
    # 4. Kinetic energy drift:
    # Synthetic elastic collisions should roughly preserve kinetic energy.
    # Later, for frictional datasets, we can replace this with bounded/dissipative energy.
    # ------------------------------------------------------------
    kinetic_cur = 0.5 * mass * (vel_cur ** 2).sum(dim=-1, keepdim=True)
    kinetic_pred = 0.5 * mass * (vel_pred ** 2).sum(dim=-1, keepdim=True)

    energy_cur = kinetic_cur.sum(dim=2)
    energy_pred = kinetic_pred.sum(dim=2)

    energy_drift = ((energy_pred - energy_cur) ** 2).mean()

    # ------------------------------------------------------------
    # 5. Action-reaction proxy:
    # For pairwise interactions, momentum change should be approximately opposite.
    # This is an approximate proxy because the current compact model does not expose
    # explicit pairwise force vectors yet.
    # ------------------------------------------------------------
    delta_p = mass * (vel_pred - vel_cur)

    dp_i = delta_p[:, :, :, None, :]
    dp_j = delta_p[:, :, None, :, :]

    pair_residual = ((dp_i + dp_j) ** 2).sum(dim=-1)

    symmetric_edge = 0.5 * (edge_prob + edge_prob.transpose(-1, -2))
    pair_weight = symmetric_edge * offdiag

    action_reaction = (pair_weight * pair_residual).sum() / pair_weight.sum().clamp_min(1.0)

    return {
        "physics_contact_consistency": contact_consistency,
        "physics_temporal_smoothness": temporal_smoothness,
        "physics_momentum_drift": momentum_drift,
        "physics_energy_drift": energy_drift,
        "physics_action_reaction": action_reaction,
    }


def weighted_physics_loss(
    physics_terms: Dict[str, torch.Tensor],
    physics_cfg: dict,
) -> torch.Tensor:
    device = next(iter(physics_terms.values())).device

    total = torch.zeros((), device=device)

    total = total + float(physics_cfg.get("contact_consistency_weight", 0.0)) * physics_terms["physics_contact_consistency"]
    total = total + float(physics_cfg.get("temporal_smoothness_weight", 0.0)) * physics_terms["physics_temporal_smoothness"]
    total = total + float(physics_cfg.get("momentum_weight", 0.0)) * physics_terms["physics_momentum_drift"]
    total = total + float(physics_cfg.get("energy_weight", 0.0)) * physics_terms["physics_energy_drift"]
    total = total + float(physics_cfg.get("action_reaction_weight", 0.0)) * physics_terms["physics_action_reaction"]

    return total
