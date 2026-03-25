"""Tests for the diffusion feature extractor."""

import torch

from da_flow.config import DAFlowConfig
from da_flow.model.diffusion import (
    DiffusionFeatureExtractor,
    LatentEncoder,
    PatchEmbed,
    SpatioTemporalTransformerBlock,
    TimestepEmbedding,
)


def _small_config() -> DAFlowConfig:
    return DAFlowConfig(
        diff_hidden_dim=64,
        diff_num_layers=2,
        diff_num_heads=4,
        diff_patch_size=2,
        diff_top_l=2,
        latent_channels=4,
        num_denoise_steps=1,
    )


class TestLatentEncoder:
    def test_output_shape(self):
        enc = LatentEncoder(latent_channels=4)
        x = torch.randn(2, 3, 64, 64)
        out = enc(x)
        assert out.shape == (2, 4, 8, 8)  # 64/8 = 8

    def test_different_sizes(self):
        enc = LatentEncoder(latent_channels=8)
        x = torch.randn(1, 3, 128, 128)
        out = enc(x)
        assert out.shape == (1, 8, 16, 16)


class TestPatchEmbed:
    def test_output_shape(self):
        pe = PatchEmbed(patch_size=2, in_channels=4, embed_dim=64)
        x = torch.randn(2, 4, 8, 8)
        tokens, Hp, Wp = pe(x)
        assert tokens.shape == (2, 16, 64)  # 8/2 * 8/2 = 16 patches
        assert Hp == 4
        assert Wp == 4


class TestTimestepEmbedding:
    def test_output_shape(self):
        te = TimestepEmbedding(dim=64)
        t = torch.tensor([0.0, 0.5, 1.0])
        out = te(t)
        assert out.shape == (3, 64)


class TestSpatioTemporalBlock:
    def test_output_shape(self):
        block = SpatioTemporalTransformerBlock(dim=64, num_heads=4)
        x = torch.randn(2, 32, 64)
        c = torch.randn(2, 64)
        out = block(x, c)
        assert out.shape == x.shape

    def test_gradients_flow(self):
        block = SpatioTemporalTransformerBlock(dim=64, num_heads=4)
        x = torch.randn(2, 16, 64, requires_grad=True)
        c = torch.randn(2, 64)
        out = block(x, c)
        out.sum().backward()
        assert x.grad is not None


class TestDiffusionFeatureExtractor:
    def test_output_shape(self):
        config = _small_config()
        extractor = DiffusionFeatureExtractor(config)
        # 2 frames, batch size 1
        frames = torch.randn(1, 2, 3, 64, 64)
        q, k, Hp, Wp = extractor(frames)
        # Output: (B*F, D, Hp, Wp)
        assert q.shape[0] == 2  # 1 batch * 2 frames
        assert q.shape[1] == config.diff_hidden_dim
        assert k.shape == q.shape

    def test_spatio_temporal_lifting(self):
        """Verify that tokens from multiple frames are lifted into joint sequence."""
        config = _small_config()
        extractor = DiffusionFeatureExtractor(config)
        # 3 frames to test multi-frame lifting
        frames = torch.randn(1, 3, 3, 64, 64)
        q, k, Hp, Wp = extractor(frames)
        assert q.shape[0] == 3  # 1 batch * 3 frames
