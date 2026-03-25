"""Correlation volume computation and lookup (RAFT-style).

Constructs a 4D cost volume from query and key feature maps via dot-product
similarity. Supports multi-level pyramid for efficient lookup at different
spatial scales.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class CorrelationVolume:
    """4D correlation volume with multi-level pyramid lookup.

    Given feature maps fmap1 (query) and fmap2 (key), computes all-pairs
    dot-product correlation. Supports efficient lookup at multiple pyramid
    levels around current flow estimates.
    """

    def __init__(
        self, fmap1: torch.Tensor, fmap2: torch.Tensor, num_levels: int = 4
    ) -> None:
        """
        Args:
            fmap1: (B, C, H, W) query features
            fmap2: (B, C, H, W) key features
            num_levels: Number of pyramid levels
        """
        self.num_levels = num_levels
        self.corr_pyramid: list[torch.Tensor] = []

        # Compute all-pairs correlation: (B, H*W, H*W)
        B, C, H, W = fmap1.shape
        fmap1_flat = fmap1.reshape(B, C, H * W)  # (B, C, N)
        fmap2_flat = fmap2.reshape(B, C, H * W)  # (B, C, N)

        corr = torch.matmul(fmap1_flat.transpose(1, 2), fmap2_flat)  # (B, N, N)
        corr = corr / (C**0.5)

        # Reshape to (B*H*W, 1, H, W) for pooling
        corr = corr.reshape(B * H * W, 1, H, W)
        self.corr_pyramid.append(corr)

        for _ in range(1, num_levels):
            corr = F.avg_pool2d(corr, 2, stride=2)
            self.corr_pyramid.append(corr)

        self._B = B
        self._H = H
        self._W = W

    def lookup(self, flow: torch.Tensor, radius: int = 4) -> torch.Tensor:
        """Look up correlation values around the current flow estimate.

        Args:
            flow: (B, 2, H, W) current flow estimate
            radius: Lookup radius (window size = 2*radius + 1)

        Returns:
            (B, num_levels * (2r+1)^2, H, W) correlation features
        """
        B, _, H, W = flow.shape

        # Generate coordinate grid
        coords = _coords_grid(B, H, W, flow.device)  # (B, 2, H, W)
        coords = coords + flow  # Warp by current flow estimate

        out_pyramid: list[torch.Tensor] = []

        for i, corr in enumerate(self.corr_pyramid):
            # Create local lookup grid around each warped coordinate
            dx = torch.linspace(-radius, radius, 2 * radius + 1, device=flow.device)
            dy = torch.linspace(-radius, radius, 2 * radius + 1, device=flow.device)
            delta = torch.stack(torch.meshgrid(dy, dx, indexing="ij"), dim=-1)  # (2r+1, 2r+1, 2)

            # Scale coordinates for this pyramid level
            scale = 1.0 / (2**i)
            centroid = coords.permute(0, 2, 3, 1) * scale  # (B, H, W, 2)
            centroid = centroid.reshape(B * H * W, 1, 1, 2)

            delta = delta.reshape(1, 2 * radius + 1, 2 * radius + 1, 2)
            coords_lvl = centroid + delta  # (B*H*W, 2r+1, 2r+1, 2)

            # Normalize to [-1, 1] for grid_sample
            corr_h, corr_w = corr.shape[2], corr.shape[3]
            coords_lvl[..., 0] = 2.0 * coords_lvl[..., 0] / max(corr_w - 1, 1) - 1.0
            coords_lvl[..., 1] = 2.0 * coords_lvl[..., 1] / max(corr_h - 1, 1) - 1.0

            sampled = F.grid_sample(
                corr, coords_lvl, align_corners=True, mode="bilinear"
            )  # (B*H*W, 1, 2r+1, 2r+1)

            sampled = sampled.reshape(B, H, W, -1).permute(0, 3, 1, 2)
            out_pyramid.append(sampled)

        return torch.cat(out_pyramid, dim=1)


def _coords_grid(
    batch: int, h: int, w: int, device: torch.device
) -> torch.Tensor:
    """Generate a coordinate grid.

    Returns:
        (batch, 2, h, w) with [x, y] coordinates
    """
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack([xx, yy], dim=0)  # (2, h, w)
    return coords.unsqueeze(0).expand(batch, -1, -1, -1)
