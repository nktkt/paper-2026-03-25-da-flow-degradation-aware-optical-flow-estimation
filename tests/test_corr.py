"""Tests for correlation volume."""

import torch

from da_flow.model.corr import CorrelationVolume, _coords_grid


class TestCoordsGrid:
    def test_shape(self):
        grid = _coords_grid(2, 8, 8, torch.device("cpu"))
        assert grid.shape == (2, 2, 8, 8)

    def test_values(self):
        grid = _coords_grid(1, 4, 4, torch.device("cpu"))
        # x coordinates should increase along width
        assert grid[0, 0, 0, 0] == 0.0
        assert grid[0, 0, 0, 3] == 3.0
        # y coordinates should increase along height
        assert grid[0, 1, 0, 0] == 0.0
        assert grid[0, 1, 3, 0] == 3.0


class TestCorrelationVolume:
    def test_pyramid_levels(self):
        fmap1 = torch.randn(2, 32, 8, 8)
        fmap2 = torch.randn(2, 32, 8, 8)
        corr = CorrelationVolume(fmap1, fmap2, num_levels=4)
        assert len(corr.corr_pyramid) == 4
        # Each level halves spatial dims
        assert corr.corr_pyramid[0].shape == (2 * 8 * 8, 1, 8, 8)
        assert corr.corr_pyramid[1].shape == (2 * 8 * 8, 1, 4, 4)
        assert corr.corr_pyramid[2].shape == (2 * 8 * 8, 1, 2, 2)
        assert corr.corr_pyramid[3].shape == (2 * 8 * 8, 1, 1, 1)

    def test_lookup_shape(self):
        fmap1 = torch.randn(2, 32, 8, 8)
        fmap2 = torch.randn(2, 32, 8, 8)
        corr = CorrelationVolume(fmap1, fmap2, num_levels=2)
        flow = torch.zeros(2, 2, 8, 8)
        out = corr.lookup(flow, radius=3)
        # Output: (B, num_levels * (2r+1)^2, H, W)
        expected_ch = 2 * (2 * 3 + 1) ** 2  # 2 * 49 = 98
        assert out.shape == (2, expected_ch, 8, 8)

    def test_self_correlation(self):
        """Self-correlation should peak at zero displacement."""
        fmap = torch.randn(1, 32, 4, 4)
        corr = CorrelationVolume(fmap, fmap, num_levels=1)
        flow = torch.zeros(1, 2, 4, 4)
        out = corr.lookup(flow, radius=2)
        # Center of the lookup window should have highest correlation
        center_idx = (2 * 2 + 1) ** 2 // 2  # center of 5x5 window
        center_vals = out[0, center_idx]
        assert center_vals.mean() > 0  # Positive self-correlation at center
