"""Shared model utilities."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def bilinear_upsample(x: torch.Tensor, factor: int) -> torch.Tensor:
    """Bilinear upsampling by an integer factor."""
    return F.interpolate(
        x, scale_factor=factor, mode="bilinear", align_corners=True
    )


class ResidualBlock(nn.Module):
    """Basic residual block with two 3x3 convolutions."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1 = nn.InstanceNorm2d(out_ch)
        self.norm2 = nn.InstanceNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = (
            nn.Conv2d(in_ch, out_ch, 1, stride=stride)
            if in_ch != out_ch or stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x)
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + residual)


class ConvGRU(nn.Module):
    """Convolutional GRU cell used in the RAFT update block."""

    def __init__(self, hidden_dim: int, input_dim: int) -> None:
        super().__init__()
        self.conv_z = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.conv_r = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.conv_q = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)

    def forward(
        self, h: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.conv_z(hx))
        r = torch.sigmoid(self.conv_r(hx))
        rh = torch.cat([r * h, x], dim=1)
        q = torch.tanh(self.conv_q(rh))
        return (1 - z) * h + z * q
