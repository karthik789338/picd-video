from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from src.losses.physics_losses import compute_physics_losses, weighted_physics_loss


def offdiag_mask(n: int, device: torch.device) -> torch.Tensor:
    return ~torch.eye(n, device=device, dtype=torch.bool)


def balanced_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: Optional[float] = None,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    if pos_weight is not None and pos_weight > 0:
        pw = torch.tensor(
            float(pos_weight),
            device=logits.device,
            dtype=logits.dtype,
        )
    else:
        pw = None

    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pw,
        reduction="none",
    )

    if focal_gamma and focal_gamma > 0:
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal = (1.0 - pt).pow(float(focal_gamma))
        bce = focal * bce

    return bce.mean()



def differentiable_contact_event_loss(
    pred_next: torch.Tensor,
    target_next: torch.Tensor,
    margin: float = 0.02,
    temperature: float = 0.01,
    pos_weight: float = 20.0,
) -> torch.Tensor:
    """
    Auxiliary event loss for Phase 4D.

    It compares contact maps induced by predicted next positions and true next positions.

    pred_next:   [B, T-1, N, 6]
    target_next: [B, T-1, N, 6]

    State dims:
        x, y, vx, vy, mass, radius
    """
    pred_pos = pred_next[..., 0:2]
    true_pos = target_next[..., 0:2]

    pred_radius = pred_next[..., 5]
    true_radius = target_next[..., 5]

    pred_i = pred_pos[:, :, :, None, :]
    pred_j = pred_pos[:, :, None, :, :]
    pred_dist = torch.norm(pred_i - pred_j, dim=-1)

    true_i = true_pos[:, :, :, None, :]
    true_j = true_pos[:, :, None, :, :]
    true_dist = torch.norm(true_i - true_j, dim=-1)

    pred_r_i = pred_radius[:, :, :, None]
    pred_r_j = pred_radius[:, :, None, :]

    true_r_i = true_radius[:, :, :, None]
    true_r_j = true_radius[:, :, None, :]

    pred_contact_logit = ((pred_r_i + pred_r_j + float(margin)) - pred_dist) / float(temperature)
    true_contact = (true_dist <= (true_r_i + true_r_j + float(margin))).float()

    n = pred_next.shape[-2]
    mask = offdiag_mask(n, pred_next.device)[None, None, :, :].expand_as(true_contact)

    logits = pred_contact_logit[mask]
    targets = true_contact[mask]

    pw = torch.tensor(
        float(pos_weight),
        device=logits.device,
        dtype=logits.dtype,
    )

    return F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pw,
    )


def compute_oracle_loss(
    outputs: Dict[str, torch.Tensor],
    states: torch.Tensor,
    edges: torch.Tensor,
    model_mode: str,
    edge_loss_weight: float,
    sparse_loss_weight: float,
    edge_pos_weight: Optional[float] = None,
    edge_focal_gamma: float = 0.0,
    physics_cfg: Optional[dict] = None,
    target_states: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    if target_states is None:
        target_states = states

    target_next = target_states[:, 1:]
    pred_next = outputs["pred_next"]
    edge_logits = outputs["edge_logits"]

    state_loss = F.mse_loss(pred_next[..., 0:4], target_next[..., 0:4])

    n = edges.shape[-1]
    mask = offdiag_mask(n, edges.device)[None, None, :, :]

    if model_mode == "nograph":
        edge_loss = torch.zeros((), device=states.device)
        sparse_loss = torch.zeros((), device=states.device)
    else:
        expanded_mask = mask.expand_as(edges)

        logits = edge_logits[expanded_mask]
        targets = edges[expanded_mask]

        edge_loss = balanced_bce_with_logits(
            logits=logits,
            targets=targets,
            pos_weight=edge_pos_weight,
            focal_gamma=edge_focal_gamma,
        )

        sparse_loss = torch.sigmoid(logits).mean()

    total = state_loss + edge_loss_weight * edge_loss + sparse_loss_weight * sparse_loss

    contact_aux_loss = torch.zeros((), device=states.device)

    contact_aux_cfg = None
    if physics_cfg is not None:
        contact_aux_cfg = physics_cfg.get("contact_auxiliary")

    if contact_aux_cfg is not None and bool(contact_aux_cfg.get("enabled", False)):
        contact_aux_loss = differentiable_contact_event_loss(
            pred_next=pred_next,
            target_next=target_next,
            margin=float(contact_aux_cfg.get("margin", 0.02)),
            temperature=float(contact_aux_cfg.get("temperature", 0.01)),
            pos_weight=float(contact_aux_cfg.get("pos_weight", 20.0)),
        )

        total = total + float(contact_aux_cfg.get("weight", 0.1)) * contact_aux_loss

    physics_total = torch.zeros((), device=states.device)
    physics_terms = {}

    if physics_cfg is not None and bool(physics_cfg.get("enabled", False)) and model_mode != "nograph":
        physics_terms = compute_physics_losses(
            states=states,
            pred_next=pred_next,
            edge_logits=edge_logits,
            contact_margin=float(physics_cfg.get("contact_margin", 0.02)),
        )

        physics_total = weighted_physics_loss(
            physics_terms=physics_terms,
            physics_cfg=physics_cfg,
        )

        total = total + physics_total

    result = {
        "loss": total,
        "state_loss": state_loss.detach(),
        "edge_loss": edge_loss.detach(),
        "sparse_loss": sparse_loss.detach(),
        "physics_loss": physics_total.detach(),
        "contact_aux_loss": contact_aux_loss.detach(),
    }

    for key, value in physics_terms.items():
        result[key] = value.detach()

    return result
