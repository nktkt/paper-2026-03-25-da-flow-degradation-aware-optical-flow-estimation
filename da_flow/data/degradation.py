"""Simplified degradation pipeline for DA-Flow.

Applies synthetic degradations to clean frames to simulate real-world
corruptions: Gaussian blur, additive noise, and JPEG compression.

NOTE: This is a simplified version. The full RealBasicVSR pipeline includes
more complex degradations (sinc filters, resize chains, video codecs).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class DegradationConfig:
    """Configuration for the degradation pipeline."""

    blur_kernel_range: tuple[int, ...] = (3, 5, 7, 9)
    blur_sigma_range: tuple[float, float] = (0.5, 3.0)
    noise_sigma_range: tuple[float, float] = (0.0, 0.1)
    jpeg_quality_range: tuple[int, int] = (30, 95)
    enable_blur: bool = True
    enable_noise: bool = True
    enable_jpeg: bool = True


class DegradationPipeline:
    """Applies synthetic degradations to clean images.

    Degradation order: blur -> noise -> JPEG compression.
    All operations work on float tensors in [0, 1] range.
    """

    def __init__(self, config: DegradationConfig | None = None) -> None:
        self.config = config or DegradationConfig()

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """Apply random degradations to an image.

        Args:
            img: (C, H, W) or (B, C, H, W) float tensor in [0, 1]

        Returns:
            Degraded image with same shape
        """
        squeeze = False
        if img.ndim == 3:
            img = img.unsqueeze(0)
            squeeze = True

        if self.config.enable_blur:
            img = self._apply_blur(img)
        if self.config.enable_noise:
            img = self._apply_noise(img)
        if self.config.enable_jpeg:
            img = self._apply_jpeg_approx(img)

        img = img.clamp(0.0, 1.0)

        if squeeze:
            img = img.squeeze(0)
        return img

    def _apply_blur(self, img: torch.Tensor) -> torch.Tensor:
        """Apply Gaussian blur with random kernel size and sigma."""
        ksize = random.choice(self.config.blur_kernel_range)
        sigma = random.uniform(*self.config.blur_sigma_range)

        # Create 1D Gaussian kernel
        x = torch.arange(ksize, device=img.device, dtype=img.dtype) - ksize // 2
        kernel_1d = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel_1d = kernel_1d / kernel_1d.sum()

        # Separable convolution
        C = img.shape[1]
        k1 = kernel_1d.reshape(1, 1, 1, -1).expand(C, -1, -1, -1)
        k2 = kernel_1d.reshape(1, 1, -1, 1).expand(C, -1, -1, -1)

        pad_h = ksize // 2
        pad_w = ksize // 2
        img = F.pad(img, (pad_w, pad_w, 0, 0), mode="reflect")
        img = F.conv2d(img, k1, groups=C)
        img = F.pad(img, (0, 0, pad_h, pad_h), mode="reflect")
        img = F.conv2d(img, k2, groups=C)
        return img

    def _apply_noise(self, img: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise with random sigma."""
        sigma = random.uniform(*self.config.noise_sigma_range)
        noise = torch.randn_like(img) * sigma
        return img + noise

    def _apply_jpeg_approx(self, img: torch.Tensor) -> torch.Tensor:
        """Approximate JPEG compression via quantization in frequency domain.

        Uses a simplified DCT-like approach. For a more accurate simulation,
        use PIL/Pillow JPEG encoding (requires CPU transfer).
        """
        quality = random.randint(*self.config.jpeg_quality_range)
        # Simplified: add quantization noise proportional to 1/quality
        noise_level = (100 - quality) / 1000.0
        noise = torch.randn_like(img) * noise_level
        return img + noise
