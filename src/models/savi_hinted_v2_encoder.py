from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SAViHintedV2Encoder(nn.Module):
    """
    SAVi-hinted v2: full-frame object-conditioned heatmap tracker.

    Difference from v1:
      - no recurrent crop drift
      - each slot is initialized from the first-frame hint
      - each frame predicts per-object heatmaps from full-frame features + slot embedding
      - coordinates are obtained by soft-argmax

    Input:
      videos: [B,T,3,H,W]
      hints:  [B,N,3] = first-frame x,y,radius

    Output:
      states: [B,T,N,3] = x,y,radius
    """

    def __init__(
        self,
        num_objects: int,
        hidden_dim: int = 128,
        slot_dim: int = 128,
        temperature: float = 0.25,
    ):
        super().__init__()

        self.num_objects = num_objects
        self.hidden_dim = hidden_dim
        self.slot_dim = slot_dim
        self.temperature = temperature

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),   # 64 -> 32
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),  # 32 -> 16
            nn.ReLU(inplace=True),
            nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.slot_init = nn.Sequential(
            nn.Linear(3, slot_dim),
            nn.ReLU(inplace=True),
            nn.Linear(slot_dim, slot_dim),
        )

        self.slot_to_filter = nn.Linear(slot_dim, hidden_dim)

        self.radius_head = nn.Sequential(
            nn.Linear(slot_dim + hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        self.slot_update = nn.GRUCell(hidden_dim + 3, slot_dim)

    def soft_argmax(self, logits: torch.Tensor):
        """
        logits: [B,N,H,W]
        returns coords [B,N,2], probs [B,N,H*W]
        """
        b, n, h, w = logits.shape

        flat = logits.reshape(b, n, h * w)
        probs = F.softmax(flat / float(self.temperature), dim=-1)

        y_grid, x_grid = torch.meshgrid(
            torch.linspace(0.0, 1.0, h, device=logits.device, dtype=logits.dtype),
            torch.linspace(0.0, 1.0, w, device=logits.device, dtype=logits.dtype),
            indexing="ij",
        )

        x_flat = x_grid.reshape(-1)
        y_flat = y_grid.reshape(-1)

        x = (probs * x_flat[None, None, :]).sum(dim=-1)
        y = (probs * y_flat[None, None, :]).sum(dim=-1)

        coords = torch.stack([x, y], dim=-1)

        return coords, probs

    def forward(self, videos: torch.Tensor, hints: torch.Tensor) -> dict[str, torch.Tensor]:
        b, t, c, h, w = videos.shape
        n = hints.shape[1]

        slot = self.slot_init(hints).reshape(b * n, self.slot_dim)

        prev = hints.clone()

        states = []
        all_probs = []

        for step in range(t):
            frame = videos[:, step]
            feat = self.backbone(frame)  # [B,Hd,hf,wf]

            _, hd, hf, wf = feat.shape

            slot_filter = self.slot_to_filter(slot).reshape(b, n, hd)

            # Dot-product slot-conditioned heatmap: [B,N,Hf,Wf]
            feat_exp = feat[:, None, :, :, :]               # [B,1,C,Hf,Wf]
            filt_exp = slot_filter[:, :, :, None, None]     # [B,N,C,1,1]
            logits = (feat_exp * filt_exp).sum(dim=2)       # [B,N,Hf,Wf]

            coords, probs = self.soft_argmax(logits)

            # Extract per-slot feature by expected feature pooling.
            probs_2d = probs.reshape(b, n, hf, wf)
            pooled = torch.einsum("bchw,bnhw->bnc", feat, probs_2d)

            radius_in = torch.cat(
                [slot.reshape(b, n, self.slot_dim), pooled],
                dim=-1,
            )

            radius = self.radius_head(radius_in).clamp(0.01, 0.12)

            cur = torch.cat([coords, radius], dim=-1)

            update_in = torch.cat([pooled.reshape(b * n, hd), cur.reshape(b * n, 3)], dim=-1)
            slot = self.slot_update(update_in, slot)

            states.append(cur)
            all_probs.append(probs)

            prev = cur

        states = torch.stack(states, dim=1)
        probs = torch.stack(all_probs, dim=1)

        return {
            "states": states,
            "heatmap_probs": probs,
        }
