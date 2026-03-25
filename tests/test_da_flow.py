"""Integration tests for the full DA-Flow model."""

import torch

from da_flow.config import DAFlowConfig
from da_flow.model.da_flow import DAFlow


def _small_config() -> DAFlowConfig:
    """Minimal config for fast testing."""
    return DAFlowConfig(
        diff_hidden_dim=64,
        diff_num_layers=2,
        diff_num_heads=4,
        diff_patch_size=2,
        diff_top_l=2,
        latent_channels=4,
        dpt_feature_dim=32,
        dpt_context_dim=16,
        cnn_output_dim=32,
        update_hidden_dim=32,
        corr_num_levels=2,
        corr_radius=3,
        train_iters=2,
        eval_iters=3,
        num_denoise_steps=1,
    )


class TestDAFlowForward:
    def test_output_shape(self):
        config = _small_config()
        model = DAFlow(config)
        model.eval()
        img1 = torch.randn(1, 3, 64, 64)
        img2 = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            preds = model(img1, img2)
        assert len(preds) == config.eval_iters
        for p in preds:
            assert p.shape == (1, 2, 64, 64)

    def test_train_mode_iters(self):
        config = _small_config()
        model = DAFlow(config)
        model.train()
        img1 = torch.randn(1, 3, 64, 64)
        img2 = torch.randn(1, 3, 64, 64)
        preds = model(img1, img2)
        assert len(preds) == config.train_iters

    def test_custom_iters(self):
        config = _small_config()
        model = DAFlow(config)
        model.eval()
        img1 = torch.randn(1, 3, 64, 64)
        img2 = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            preds = model(img1, img2, iters=5)
        assert len(preds) == 5

    def test_gradient_flow(self):
        """Verify gradients can flow through the entire model."""
        config = _small_config()
        model = DAFlow(config)
        model.train()
        img1 = torch.randn(1, 3, 64, 64)
        img2 = torch.randn(1, 3, 64, 64)
        preds = model(img1, img2)
        loss = preds[-1].sum()
        loss.backward()
        # Check that at least some parameters got gradients
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters()
            if p.requires_grad
        )
        assert has_grad

    def test_batch_size_two(self):
        config = _small_config()
        model = DAFlow(config)
        model.eval()
        img1 = torch.randn(2, 3, 64, 64)
        img2 = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            preds = model(img1, img2)
        for p in preds:
            assert p.shape == (2, 2, 64, 64)

    def test_flow_output_is_finite(self):
        config = _small_config()
        model = DAFlow(config)
        model.eval()
        img1 = torch.randn(1, 3, 64, 64)
        img2 = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            preds = model(img1, img2)
        for p in preds:
            assert torch.isfinite(p).all()
