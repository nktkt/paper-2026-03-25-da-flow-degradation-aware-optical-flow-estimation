"""DPT (Dense Prediction Transformer) upsampling heads.

Implements three DPT heads that upsample diffusion features from 1/16 to 1/8
resolution:
- DPT_Q: query correspondence features
- DPT_K: key correspondence features
- DPT_ctx: context features for the update operator

The DPT architecture uses a feature pyramid with scales (1, 1, 2, 2) as
described in the paper, with reassembly via 1x1 conv + bilinear upsampling.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from da_flow.config import DAFlowConfig


class ReassembleBlock(nn.Module):
    """Reassemble features at a given scale."""

    def __init__(self, in_dim: int, out_dim: int, scale: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim, 1)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        if self.scale > 1:
            x = F.interpolate(
                x, scale_factor=self.scale, mode="bilinear", align_corners=True
            )
        return x


class FusionBlock(nn.Module):
    """Feature fusion block with residual convolutions."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.res1 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1),
        )
        self.res2 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor | None = None
    ) -> torch.Tensor:
        if skip is not None:
            x = x + skip
        x = self.relu(x + self.res1(x))
        x = self.relu(x + self.res2(x))
        return x


class DPTHead(nn.Module):
    """Single DPT head that upsamples from 1/16 to 1/8 resolution.

    Takes features from multiple transformer layers and fuses them via
    a feature pyramid, then upsamples by 2x to reach 1/8 resolution.
    """

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int
    ) -> None:
        super().__init__()
        # Reassemble blocks for each layer tap
        # Scales: (1, 1, 2, 2) as per paper
        scales = [1, 1, 2, 2]
        actual_layers = min(num_layers, len(scales))
        self.reassemble = nn.ModuleList(
            [ReassembleBlock(in_dim, hidden_dim, scales[i]) for i in range(actual_layers)]
        )
        self.num_taps = actual_layers

        # Fusion blocks (process from deepest to shallowest)
        self.fusion = nn.ModuleList(
            [FusionBlock(hidden_dim) for _ in range(actual_layers)]
        )

        # Final 2x upsample to go from 1/16 to 1/8
        self.upsample = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(hidden_dim, out_dim, 1),
        )

    def forward(self, layer_features: list[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            layer_features: List of (B, C, H, W) features from transformer layers
                           (from shallowest to deepest)

        Returns:
            (B, out_dim, 2*H, 2*W) upsampled features
        """
        feats = layer_features[-self.num_taps :]

        # Reassemble
        reassembled = [
            self.reassemble[i](feats[i]) for i in range(self.num_taps)
        ]

        # Fuse from deepest to shallowest
        x = self.fusion[-1](reassembled[-1])
        for i in range(self.num_taps - 2, -1, -1):
            # Resize x to match reassembled[i] if needed
            if x.shape[-2:] != reassembled[i].shape[-2:]:
                x = F.interpolate(
                    x,
                    size=reassembled[i].shape[-2:],
                    mode="bilinear",
                    align_corners=True,
                )
            x = self.fusion[i](reassembled[i], x)

        return self.upsample(x)


class DPTUpsampler(nn.Module):
    """Three DPT heads for upsampling diffusion features.

    Produces:
    - Q features (dpt_feature_dim channels) for query frame correspondence
    - K features (dpt_feature_dim channels) for key frame correspondence
    - Context features (dpt_context_dim channels) for the GRU update operator
    """

    def __init__(self, config: DAFlowConfig) -> None:
        super().__init__()
        dim = config.diff_hidden_dim
        hidden = 256

        self.head_q = DPTHead(dim, hidden, config.dpt_feature_dim, config.diff_top_l)
        self.head_k = DPTHead(dim, hidden, config.dpt_feature_dim, config.diff_top_l)
        self.head_ctx = DPTHead(dim, hidden, config.dpt_context_dim, config.diff_top_l)

    def forward(
        self, layer_features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            layer_features: List of (B, D, H, W) from top-L transformer layers

        Returns:
            q: (B, dpt_feature_dim, 2H, 2W)
            k: (B, dpt_feature_dim, 2H, 2W)
            ctx: (B, dpt_context_dim, 2H, 2W)
        """
        q = self.head_q(layer_features)
        k = self.head_k(layer_features)
        ctx = self.head_ctx(layer_features)
        return q, k, ctx
