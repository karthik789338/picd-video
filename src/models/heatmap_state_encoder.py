from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class HeatmapObjectStateEncoder(nn.Module):
    """
    Identity-preserving heatmap encoder for Phase 5C.

    Input:
        frame: [B, 3, H, W]

    Output:
        object attributes: [B, N, 3]
        dims: x, y, radius

    Each object has its own heatmap channel. Coordinates are obtained with
    differentiable soft-argmax, which is more localization-friendly than
    direct coordinate regression.
    """

    def __init__(
        self,
        num_objects: int,
        hidden_dim: int = 128,
        temperature: float = 0.5,
    ):
        super().__init__()

        self.num_objects = num_objects
        self.temperature = temperature

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),  # 64 -> 32
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),  # 32 -> 16
            nn.ReLU(inplace=True),

            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )

        self.heatmap_head = nn.Conv2d(
            hidden_dim,
            num_objects,
            kernel_size=1,
        )

        self.radius_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_objects),
            nn.Sigmoid(),
        )

    def soft_argmax(self, heatmap_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        heatmap_logits: [B, N, H, W]

        Returns:
            coords: [B, N, 2] normalized x,y in [0,1]
            probs:  [B, N, H*W]
        """
        b, n, h, w = heatmap_logits.shape

        flat = heatmap_logits.view(b, n, h * w)
        probs = F.softmax(flat / float(self.temperature), dim=-1)

        y_grid, x_grid = torch.meshgrid(
            torch.linspace(0.0, 1.0, h, device=heatmap_logits.device),
            torch.linspace(0.0, 1.0, w, device=heatmap_logits.device),
            indexing="ij",
        )

        x_flat = x_grid.reshape(-1)
        y_flat = y_grid.reshape(-1)

        x = (probs * x_flat[None, None, :]).sum(dim=-1)
        y = (probs * y_flat[None, None, :]).sum(dim=-1)

        coords = torch.stack([x, y], dim=-1)

        return coords, probs

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(frames)

        heatmap_logits = self.heatmap_head(feat)
        coords, heatmap_probs = self.soft_argmax(heatmap_logits)

        radius = self.radius_head(feat).unsqueeze(-1)

        state = torch.cat([coords, radius], dim=-1)

        return {
            "state": state,
            "heatmap_logits": heatmap_logits,
            "heatmap_probs": heatmap_probs,
        }
