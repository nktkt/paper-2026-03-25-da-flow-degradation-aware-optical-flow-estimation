"""Tests for the degradation pipeline."""

import torch

from da_flow.data.degradation import DegradationConfig, DegradationPipeline


class TestDegradationPipeline:
    def test_output_range(self):
        pipeline = DegradationPipeline()
        img = torch.rand(3, 64, 64)
        out = pipeline(img)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_preserves_shape(self):
        pipeline = DegradationPipeline()
        img = torch.rand(3, 64, 64)
        out = pipeline(img)
        assert out.shape == img.shape

    def test_batched(self):
        pipeline = DegradationPipeline()
        img = torch.rand(4, 3, 64, 64)
        out = pipeline(img)
        assert out.shape == img.shape

    def test_no_degradation(self):
        config = DegradationConfig(
            enable_blur=False, enable_noise=False, enable_jpeg=False
        )
        pipeline = DegradationPipeline(config)
        img = torch.rand(3, 64, 64)
        out = pipeline(img)
        assert torch.allclose(out, img)

    def test_blur_only(self):
        config = DegradationConfig(
            enable_blur=True, enable_noise=False, enable_jpeg=False
        )
        pipeline = DegradationPipeline(config)
        img = torch.rand(3, 64, 64)
        out = pipeline(img)
        # Blurred image should differ from original
        assert not torch.allclose(out, img, atol=1e-3)
