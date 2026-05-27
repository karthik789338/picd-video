from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn


def pairwise_features(states: torch.Tensor) -> torch.Tensor:
    """
    Build directed pair features.

    states: [B, N, D]

    Output:
        [B, N_receiver, N_sender, 3D + 1]
    """
    b, n, d = states.shape

    recv = states[:, :, None, :].expand(b, n, n, d)
    send = states[:, None, :, :].expand(b, n, n, d)
    diff = send - recv
    dist = torch.norm(diff[..., 0:2], dim=-1, keepdim=True)

    return torch.cat([recv, send, diff, dist], dim=-1)


class EdgeMLP(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()

        in_dim = 3 * state_dim + 1

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        feats = pairwise_features(states)
        logits = self.net(feats).squeeze(-1)

        n = states.shape[1]
        eye = torch.eye(n, device=states.device, dtype=torch.bool)[None, :, :]
        logits = logits.masked_fill(eye, -20.0)

        return logits


class DynamicsCore(nn.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        message_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        pair_dim = 3 * state_dim + 1

        # Self dynamics lets even the no-graph baseline learn object-wise motion.
        self.self_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

        self.msg_net = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, message_dim),
            nn.ReLU(),
        )

        self.rel_update_net = nn.Sequential(
            nn.Linear(state_dim + message_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        states: torch.Tensor,
        adj_prob: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        states: [B, N, 6]

        State dimensions:
            x, y, vx, vy, mass, radius
        """
        b, n, d = states.shape

        self_delta = self.self_net(states)

        if adj_prob is None:
            rel_delta = torch.zeros_like(self_delta)
        else:
            pair_feats = pairwise_features(states)
            messages = self.msg_net(pair_feats)
            weighted_messages = messages * adj_prob.unsqueeze(-1)
            aggregated = weighted_messages.sum(dim=2)

            update_input = torch.cat([states, aggregated], dim=-1)
            rel_delta = self.rel_update_net(update_input)

        delta = self_delta + rel_delta

        pred = states.clone()
        pred[..., 0:4] = pred[..., 0:4] + delta
        pred[..., 4:6] = states[..., 4:6]

        return pred


class PICDOracleModel(nn.Module):
    def __init__(
        self,
        state_dim: int = 6,
        hidden_dim: int = 128,
        edge_hidden_dim: int = 128,
        message_dim: int = 128,
        dropout: float = 0.0,
        mode: str = "dynamic",
    ):
        super().__init__()

        if mode not in {"dynamic", "static", "nograph"}:
            raise ValueError(f"Unknown mode: {mode}")

        self.mode = mode

        self.edge_mlp = EdgeMLP(
            state_dim=state_dim,
            hidden_dim=edge_hidden_dim,
            dropout=dropout,
        )

        self.dynamics = DynamicsCore(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            message_dim=message_dim,
            dropout=dropout,
        )

    def infer_edges(
        self,
        states_t: torch.Tensor,
        static_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.mode == "nograph":
            b, n, _ = states_t.shape
            return torch.full(
                (b, n, n),
                -20.0,
                device=states_t.device,
                dtype=states_t.dtype,
            )

        if self.mode == "static" and static_ref is not None:
            return self.edge_mlp(static_ref)

        return self.edge_mlp(states_t)

    def forward_sequence(self, states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Teacher-forced one-step prediction.

        states: [B, T, N, D]

        Returns:
            pred_next: [B, T-1, N, D]
            edge_logits: [B, T-1, N, N]
        """
        b, t, n, d = states.shape

        static_ref = states[:, 0] if self.mode == "static" else None

        preds = []
        logits_all = []

        for step in range(t - 1):
            cur = states[:, step]

            logits = self.infer_edges(cur, static_ref=static_ref)
            adj_prob = torch.sigmoid(logits) if self.mode != "nograph" else None

            pred = self.dynamics(cur, adj_prob)

            preds.append(pred)
            logits_all.append(logits)

        return {
            "pred_next": torch.stack(preds, dim=1),
            "edge_logits": torch.stack(logits_all, dim=1),
        }

    @torch.no_grad()
    def rollout(
        self,
        init_state: torch.Tensor,
        steps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Autoregressive rollout.

        init_state: [B, N, D]

        Returns:
            states: [B, steps+1, N, D]
            edge_logits: [B, steps, N, N]
        """
        cur = init_state
        static_ref = init_state if self.mode == "static" else None

        states = [cur]
        logits_all = []

        for _ in range(steps):
            logits = self.infer_edges(cur, static_ref=static_ref)
            adj_prob = torch.sigmoid(logits) if self.mode != "nograph" else None

            nxt = self.dynamics(cur, adj_prob)

            states.append(nxt)
            logits_all.append(logits)

            cur = nxt

        return torch.stack(states, dim=1), torch.stack(logits_all, dim=1)
