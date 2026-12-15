"""Section 7: "Temporal neural network...predict joint rotations represented using quaternions."
A small GRU - the architecture class taken from studying ExtendedMocap (see
REFERENCE_ANALYSIS.md), re-implemented from scratch and much smaller (this dataset is far
smaller than a Blender-rendered one, so a large network would just memorise it)."""
from __future__ import annotations

import torch
import torch.nn as nn


class QuaternionCorrectorGRU(nn.Module):
    """Input: (B, W, 4) a window of W noisy quaternions. Output: (B, 4) the corrected
    quaternion for the window's center frame, L2-normalised to stay a valid unit quaternion."""

    def __init__(self, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(input_size=4, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32), nn.LeakyReLU(0.1), nn.Linear(32, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)
        out = self.head(h_n[-1])
        return out / (out.norm(dim=-1, keepdim=True) + 1e-8)


def quaternion_geodesic_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean angular distance (radians) between predicted and target unit quaternions - the
    physically meaningful loss for rotations (plain L2 on the raw [w,x,y,z] components
    under/over-penalises depending on rotation magnitude; geodesic distance does not). Handles
    the q/-q double-cover by taking abs(dot)."""
    dot = torch.sum(pred * target, dim=-1).clamp(-1.0, 1.0)
    return torch.mean(2.0 * torch.acos(torch.abs(dot)))


def quaternion_angle_error_deg(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dot = torch.sum(pred * target, dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(2.0 * torch.acos(torch.abs(dot)))
