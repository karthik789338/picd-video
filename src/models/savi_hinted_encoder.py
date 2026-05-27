from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SAViHintedSlotEncoder(nn.Module):
    """
    Lightweight SAVi-style hinted slot tracker.

    This is a supervised object-centric video encoder:
      - first-frame object hints initialize slots
      - each slot extracts a local crop around its previous predicted center
      - a recurrent slot state predicts center/radius at every frame

    Input:
      videos: [B, T, 3, H, W]
      hints:  [B, N, 3] = first-frame x, y, radius

    Output:
      states: [B, T, N, 3] = x, y, radius
    """

    def __init__(
        self,
        num_objects: int,
        crop_size: int = 16,
        hidden_dim: int = 128,
        slot_dim: int = 128,
    ):
        super().__init__()

        self.num_objects = num_objects
        self.crop_size = crop_size
        self.slot_dim = slot_dim

        self.hint_embed = nn.Sequential(
            nn.Linear(3, slot_dim),
            nn.ReLU(inplace=True),
            nn.Linear(slot_dim, slot_dim),
        )

        self.crop_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.gru = nn.GRUCell(hidden_dim + 3, slot_dim)

        self.head = nn.Sequential(
            nn.Linear(slot_dim, slot_dim),
            nn.ReLU(inplace=True),
            nn.Linear(slot_dim, 3),
        )

    def extract_crops(self, frame: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        """
        frame:   [B, 3, H, W]
        centers: [B, N, 2] in [0,1]

        returns crops: [B*N, 3, crop_size, crop_size]
        """
        b, c, h, w = frame.shape
        n = centers.shape[1]

        # Grid around each center, normalized for grid_sample.
        lin = torch.linspace(
            -1.0,
            1.0,
            self.crop_size,
            device=frame.device,
            dtype=frame.dtype,
        )

        yy, xx = torch.meshgrid(lin, lin, indexing="ij")

        # crop half-width as fraction of image.
        crop_scale = 0.25

        base_grid = torch.stack([xx, yy], dim=-1) * crop_scale
        base_grid = base_grid[None, None, :, :, :]  # [1,1,S,S,2]

        center_grid = centers * 2.0 - 1.0
        center_grid = center_grid[:, :, None, None, :]  # [B,N,1,1,2]

        grid = center_grid + base_grid
        grid = grid.reshape(b * n, self.crop_size, self.crop_size, 2)

        frame_rep = frame[:, None].expand(b, n, c, h, w).reshape(b * n, c, h, w)

        crops = F.grid_sample(
            frame_rep,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

        return crops

    def forward(self, videos: torch.Tensor, hints: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        videos: [B,T,3,H,W]
        hints:  [B,N,3]
        """
        b, t, c, h, w = videos.shape
        n = hints.shape[1]

        slot = self.hint_embed(hints).reshape(b * n, self.slot_dim)

        prev_state = hints.clone()
        states = []

        for step in range(t):
            frame = videos[:, step]

            crops = self.extract_crops(
                frame=frame,
                centers=prev_state[..., 0:2],
            )

            crop_feat = self.crop_cnn(crops)

            prev_flat = prev_state.reshape(b * n, 3)
            gru_in = torch.cat([crop_feat, prev_flat], dim=-1)

            slot = self.gru(gru_in, slot)

            delta = self.head(slot).reshape(b, n, 3)

            # Bounded residual update.
            dxy = 0.10 * torch.tanh(delta[..., 0:2])
            radius = torch.sigmoid(delta[..., 2:3])

            xy = torch.clamp(prev_state[..., 0:2] + dxy, 0.0, 1.0)
            radius = torch.clamp(radius, 0.01, 0.12)

            cur_state = torch.cat([xy, radius], dim=-1)

            states.append(cur_state)
            prev_state = cur_state

        states = torch.stack(states, dim=1)

        return {
            "states": states,
        }
