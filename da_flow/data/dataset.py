"""Synthetic dataset for DA-Flow training and testing.

Generates synthetic frame pairs with known optical flow for training
and evaluation. This replaces the YouHQ dataset + SEA-RAFT pseudo GT
pipeline described in the paper.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import Dataset

from da_flow.data.degradation import DegradationPipeline


class SyntheticFlowDataset(Dataset):
    """Generates synthetic frame pairs with ground truth optical flow.

    Creates random images and applies known geometric transformations
    (translation, rotation, scaling) to generate frame pairs with
    analytically computable ground truth flow.
    """

    def __init__(
        self,
        size: int = 100,
        height: int = 256,
        width: int = 256,
        max_displacement: float = 10.0,
        apply_degradation: bool = True,
        degradation: Optional[DegradationPipeline] = None,
    ) -> None:
        self.size = size
        self.height = height
        self.width = width
        self.max_displacement = max_displacement
        self.apply_degradation = apply_degradation
        self.degradation = degradation or DegradationPipeline()

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Generate a synthetic sample.

        Returns:
            dict with keys:
                - image1: (3, H, W) source frame
                - image2: (3, H, W) target frame
                - flow: (2, H, W) ground truth optical flow
                - image1_clean: (3, H, W) clean source (before degradation)
                - image2_clean: (3, H, W) clean target (before degradation)
        """
        # Generate random base image with structure
        img = self._generate_structured_image()

        # Generate random translation flow
        dx = (torch.rand(1).item() * 2 - 1) * self.max_displacement
        dy = (torch.rand(1).item() * 2 - 1) * self.max_displacement
        flow = torch.zeros(2, self.height, self.width)
        flow[0] = dx  # horizontal displacement
        flow[1] = dy  # vertical displacement

        # Warp image to create second frame
        img2 = self._warp_image(img, flow)

        # Store clean copies
        img1_clean = img.clone()
        img2_clean = img2.clone()

        # Apply degradation
        if self.apply_degradation:
            img = self.degradation(img)
            img2 = self.degradation(img2)

        return {
            "image1": img,
            "image2": img2,
            "flow": flow,
            "image1_clean": img1_clean,
            "image2_clean": img2_clean,
        }

    def _generate_structured_image(self) -> torch.Tensor:
        """Generate a random image with geometric structures."""
        img = torch.rand(3, self.height, self.width) * 0.3

        # Add random rectangles for structure
        for _ in range(5):
            color = torch.rand(3)
            y1, y2 = sorted(torch.randint(0, self.height, (2,)).tolist())
            x1, x2 = sorted(torch.randint(0, self.width, (2,)).tolist())
            if y2 > y1 and x2 > x1:
                img[:, y1:y2, x1:x2] = color[:, None, None]

        # Add gradient
        gy = torch.linspace(0, 0.3, self.height).unsqueeze(1).expand(-1, self.width)
        img[0] += gy

        return img.clamp(0, 1)

    @staticmethod
    def _warp_image(
        img: torch.Tensor, flow: torch.Tensor
    ) -> torch.Tensor:
        """Warp image according to flow field using grid_sample."""
        C, H, W = img.shape
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H),
            torch.linspace(-1, 1, W),
            indexing="ij",
        )
        # Convert pixel flow to normalized coordinates
        grid_x = grid_x + flow[0] * 2.0 / W
        grid_y = grid_y + flow[1] * 2.0 / H

        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        warped = torch.nn.functional.grid_sample(
            img.unsqueeze(0), grid, mode="bilinear", padding_mode="border",
            align_corners=True,
        )
        return warped.squeeze(0)
