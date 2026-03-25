"""GRU-based iterative update block (RAFT-style).

The update block takes correlation features, current flow, and context,
and produces a flow residual update through a convolutional GRU.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from da_flow.config import DAFlowConfig
from da_flow.model.utils import ConvGRU


class MotionEncoder(nn.Module):
    """Encodes correlation features and current flow into a motion representation."""

    def __init__(self, corr_channels: int, flow_channels: int = 2) -> None:
        super().__init__()
        self.corr_conv = nn.Sequential(
            nn.Conv2d(corr_channels, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 192, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.flow_conv = nn.Sequential(
            nn.Conv2d(flow_channels, 128, 7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(192 + 64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.out_channels = 128

    def forward(
        self, corr: torch.Tensor, flow: torch.Tensor
    ) -> torch.Tensor:
        corr_feat = self.corr_conv(corr)
        flow_feat = self.flow_conv(flow)
        return self.out_conv(torch.cat([corr_feat, flow_feat], dim=1))


class FlowHead(nn.Module):
    """Predicts flow residual from GRU hidden state."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden_dim, 2, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.relu(self.conv1(x)))


class UpdateBlock(nn.Module):
    """RAFT-style iterative update block.

    Each iteration:
    1. Encode motion from correlation lookup + current flow
    2. Update GRU hidden state with motion features + context
    3. Predict flow residual from updated hidden state
    """

    def __init__(self, config: DAFlowConfig) -> None:
        super().__init__()
        hdim = config.update_hidden_dim
        corr_ch = config.corr_channels
        ctx_dim = config.dpt_context_dim + config.cnn_output_dim

        self.motion_encoder = MotionEncoder(corr_ch)
        self.gru = ConvGRU(hdim, self.motion_encoder.out_channels + ctx_dim)
        self.flow_head = FlowHead(hdim)

    def forward(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        corr: torch.Tensor,
        flow: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden: (B, hdim, H, W) GRU hidden state
            context: (B, cdim, H, W) spatial context
            corr: (B, corr_ch, H, W) correlation lookup features
            flow: (B, 2, H, W) current flow estimate

        Returns:
            hidden: Updated GRU hidden state
            delta_flow: (B, 2, H, W) predicted flow residual
        """
        motion = self.motion_encoder(corr, flow)
        inp = torch.cat([motion, context], dim=1)
        hidden = self.gru(hidden, inp)
        delta_flow = self.flow_head(hidden)
        return hidden, delta_flow
