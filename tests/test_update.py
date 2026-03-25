"""Tests for the GRU update block."""

import torch

from da_flow.config import DAFlowConfig
from da_flow.model.update import FlowHead, MotionEncoder, UpdateBlock


def _small_config() -> DAFlowConfig:
    return DAFlowConfig(
        update_hidden_dim=32,
        dpt_context_dim=16,
        cnn_output_dim=32,
        corr_num_levels=2,
        corr_radius=3,
    )


class TestMotionEncoder:
    def test_output_shape(self):
        corr_ch = 2 * (2 * 3 + 1) ** 2  # 98
        enc = MotionEncoder(corr_ch)
        corr = torch.randn(2, corr_ch, 8, 8)
        flow = torch.randn(2, 2, 8, 8)
        out = enc(corr, flow)
        assert out.shape == (2, 128, 8, 8)


class TestFlowHead:
    def test_output_shape(self):
        head = FlowHead(hidden_dim=32)
        x = torch.randn(2, 32, 8, 8)
        out = head(x)
        assert out.shape == (2, 2, 8, 8)


class TestUpdateBlock:
    def test_output_shapes(self):
        config = _small_config()
        block = UpdateBlock(config)
        B, H, W = 2, 8, 8
        hidden = torch.randn(B, config.update_hidden_dim, H, W)
        ctx = torch.randn(B, config.dpt_context_dim + config.cnn_output_dim, H, W)
        corr = torch.randn(B, config.corr_channels, H, W)
        flow = torch.randn(B, 2, H, W)

        new_hidden, delta = block(hidden, ctx, corr, flow)
        assert new_hidden.shape == hidden.shape
        assert delta.shape == (B, 2, H, W)

    def test_gradients(self):
        config = _small_config()
        block = UpdateBlock(config)
        B, H, W = 1, 4, 4
        hidden = torch.randn(B, config.update_hidden_dim, H, W, requires_grad=True)
        ctx = torch.randn(B, config.dpt_context_dim + config.cnn_output_dim, H, W)
        corr = torch.randn(B, config.corr_channels, H, W)
        flow = torch.randn(B, 2, H, W)

        _, delta = block(hidden, ctx, corr, flow)
        delta.sum().backward()
        assert hidden.grad is not None
