"""CNN feature encoder (RAFT-style).

Extracts convolutional features from input frames at 1/8 resolution.
These features capture fine-grained local details that complement the
degradation-aware diffusion features.

Also provides a context encoder that produces the initial hidden state
and context for the GRU update block.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from da_flow.config import DAFlowConfig
from da_flow.model.utils import ResidualBlock


class CNNEncoder(nn.Module):
    """RAFT-style CNN encoder producing features at 1/8 resolution.

    Architecture: conv stem -> 3 stages of residual blocks with stride-2
    downsampling, yielding 8x spatial reduction.
    """

    def __init__(self, config: DAFlowConfig) -> None:
        super().__init__()
        out_dim = config.cnn_output_dim

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
        self.norm1 = nn.InstanceNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Stage 1: 1/2 -> 1/4
        self.layer1 = nn.Sequential(
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 96, stride=2),
        )
        # Stage 2: 1/4 -> 1/8
        self.layer2 = nn.Sequential(
            ResidualBlock(96, 128, stride=1),
            ResidualBlock(128, out_dim, stride=2),
        )

        self.conv_out = nn.Conv2d(out_dim, out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) input RGB frames

        Returns:
            (B, cnn_output_dim, H/8, W/8) feature maps
        """
        x = self.relu(self.norm1(self.conv1(x)))  # 1/2
        x = self.layer1(x)  # 1/4
        x = self.layer2(x)  # 1/8
        return self.conv_out(x)


class ContextEncoder(nn.Module):
    """Context encoder producing initial hidden state and context features.

    Similar architecture to the feature encoder but outputs two sets of
    features: the GRU hidden state (tanh activated) and spatial context
    (ReLU activated).
    """

    def __init__(self, config: DAFlowConfig) -> None:
        super().__init__()
        hdim = config.update_hidden_dim
        cdim = config.dpt_context_dim + config.cnn_output_dim

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
        self.norm1 = nn.InstanceNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = nn.Sequential(
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 96, stride=2),
        )
        self.layer2 = nn.Sequential(
            ResidualBlock(96, 128, stride=1),
            ResidualBlock(128, 256, stride=2),
        )

        self.hidden_proj = nn.Conv2d(256, hdim, 1)
        self.context_proj = nn.Conv2d(256, cdim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, H, W) input RGB frame (query frame)

        Returns:
            hidden: (B, hdim, H/8, W/8) initial GRU hidden state
            context: (B, cdim, H/8, W/8) spatial context features
        """
        x = self.relu(self.norm1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)

        hidden = torch.tanh(self.hidden_proj(x))
        context = torch.relu(self.context_proj(x))
        return hidden, context
