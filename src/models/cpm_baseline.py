from __future__ import annotations

import torch
from torch import nn


class CPMStyleGRUDynamics(nn.Module):
    """
    CPM-style latent recurrent dynamics baseline.

    It models object-state dynamics with a sequence-level latent recurrent state,
    but it does not infer pairwise dynamic causal graphs.

    Input state:
        [B, N, D], D=6: x, y, vx, vy, mass, radius
    """

    def __init__(
        self,
        num_objects: int,
        state_dim: int = 6,
        hidden_dim: int = 256,
        context_layers: int = 1,
        dropout: float = 0.0,
        state_delta_scale: float = 0.25,
        copy_static_attrs: bool = True,
        pos_min: float = 0.0,
        pos_max: float = 1.0,
        vel_min: float = -1.0,
        vel_max: float = 1.0,
        radius_min: float = 0.005,
        radius_max: float = 0.15,
    ):
        super().__init__()

        self.num_objects = int(num_objects)
        self.state_dim = int(state_dim)
        self.flat_dim = self.num_objects * self.state_dim
        self.hidden_dim = int(hidden_dim)
        self.state_delta_scale = float(state_delta_scale)
        self.copy_static_attrs = bool(copy_static_attrs)

        self.pos_min = float(pos_min)
        self.pos_max = float(pos_max)
        self.vel_min = float(vel_min)
        self.vel_max = float(vel_max)
        self.radius_min = float(radius_min)
        self.radius_max = float(radius_max)

        self.context_encoder = nn.GRU(
            input_size=self.flat_dim,
            hidden_size=self.hidden_dim,
            num_layers=int(context_layers),
            batch_first=True,
            dropout=float(dropout) if int(context_layers) > 1 else 0.0,
        )

        self.transition = nn.GRUCell(
            input_size=self.flat_dim,
            hidden_size=self.hidden_dim,
        )

        self.decoder = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.flat_dim),
        )

    def flatten_state(self, states: torch.Tensor) -> torch.Tensor:
        return states.reshape(states.shape[0], -1)

    def clamp_state(self, states: torch.Tensor) -> torch.Tensor:
        """
        Clamp state without in-place slice writes.

        This avoids PyTorch autograd version-counter errors during CPM training.
        """
        pos = torch.clamp(states[..., 0:2], self.pos_min, self.pos_max)
        vel = torch.clamp(states[..., 2:4], self.vel_min, self.vel_max)
        mass = torch.clamp(states[..., 4:5], 0.05, 20.0)
        radius = torch.clamp(states[..., 5:6], self.radius_min, self.radius_max)

        return torch.cat([pos, vel, mass, radius], dim=-1)

    def encode_context(self, context_states: torch.Tensor) -> torch.Tensor:
        """
        context_states: [B, C, N, D]
        returns hidden: [B, H]
        """
        b, c, n, d = context_states.shape

        flat = context_states.reshape(b, c, n * d)
        _, h = self.context_encoder(flat)

        return h[-1]

    def step(self, cur_state: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        cur_state: [B, N, D]
        hidden:    [B, H]
        """
        flat = self.flatten_state(cur_state)

        hidden = self.transition(flat, hidden)

        delta = self.decoder(hidden).reshape(
            cur_state.shape[0],
            self.num_objects,
            self.state_dim,
        )

        delta = self.state_delta_scale * torch.tanh(delta)

        nxt_raw = cur_state + delta

        if self.copy_static_attrs:
            # Avoid in-place writes. Keep predicted position/velocity but copy mass/radius.
            nxt = torch.cat(
                [
                    nxt_raw[..., 0:4],
                    cur_state[..., 4:6],
                ],
                dim=-1,
            )
        else:
            nxt = nxt_raw

        nxt = self.clamp_state(nxt)

        return nxt, hidden

    def teacher_force(self, states: torch.Tensor, context_len: int = 1) -> torch.Tensor:
        """
        states: [B, T, N, D]
        returns predicted next states: [B, T-context_len, N, D]
        """
        context = states[:, :context_len]
        hidden = self.encode_context(context)

        preds = []

        for t in range(context_len - 1, states.shape[1] - 1):
            cur = states[:, t]
            nxt, hidden = self.step(cur, hidden)
            preds.append(nxt)

        return torch.stack(preds, dim=1)

    @torch.no_grad()
    def rollout(self, context_states: torch.Tensor, steps: int) -> torch.Tensor:
        """
        context_states: [B, C, N, D]
        returns rollout: [B, steps+1, N, D], starting from last context state
        """
        hidden = self.encode_context(context_states)

        cur = context_states[:, -1]
        cur = self.clamp_state(cur)

        states = [cur]

        for _ in range(int(steps)):
            cur, hidden = self.step(cur, hidden)
            states.append(cur)

        return torch.stack(states, dim=1)
