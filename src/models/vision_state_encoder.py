from __future__ import annotations

import torch
from torch import nn


class CNNObjectStateEncoder(nn.Module):
    """
    Supervised visual object-state encoder for Phase 5B.

    Input:
        frame: [B, 3, H, W]

    Output:
        object attributes: [B, N, 3]
        dims: x, y, radius

    Mass is intentionally not predicted in Phase 5B because mass is not
    directly visible from one frame in this synthetic setting.
    """

    def __init__(
        self,
        num_objects: int,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.num_objects = num_objects

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_objects * 3),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        frames: [B, 3, H, W], values in [0, 1]
        """
        feat = self.cnn(frames)
        raw = self.head(feat)
        out = raw.view(frames.shape[0], self.num_objects, 3)

        # x, y, radius in normalized range.
        out = torch.sigmoid(out)

        return out
