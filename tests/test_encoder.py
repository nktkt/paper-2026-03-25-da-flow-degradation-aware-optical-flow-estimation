"""Tests for CNN encoder and context encoder."""

import torch

from da_flow.config import DAFlowConfig
from da_flow.model.encoder import CNNEncoder, ContextEncoder


def _small_config() -> DAFlowConfig:
    return DAFlowConfig(
        cnn_output_dim=64,
        update_hidden_dim=32,
        dpt_context_dim=16,
    )


class TestCNNEncoder:
    def test_output_shape(self):
        config = _small_config()
        enc = CNNEncoder(config)
        x = torch.randn(2, 3, 128, 128)
        out = enc(x)
        assert out.shape == (2, 64, 16, 16)  # 128/8 = 16

    def test_different_input_size(self):
        config = _small_config()
        enc = CNNEncoder(config)
        x = torch.randn(1, 3, 256, 256)
        out = enc(x)
        assert out.shape == (1, 64, 32, 32)


class TestContextEncoder:
    def test_output_shapes(self):
        config = _small_config()
        enc = ContextEncoder(config)
        x = torch.randn(2, 3, 128, 128)
        hidden, context = enc(x)
        assert hidden.shape == (2, 32, 16, 16)  # hdim
        assert context.shape == (2, 80, 16, 16)  # dpt_ctx + cnn_out = 16 + 64

    def test_hidden_activation(self):
        """Hidden state should be in [-1, 1] range (tanh)."""
        config = _small_config()
        enc = ContextEncoder(config)
        x = torch.randn(2, 3, 128, 128)
        hidden, _ = enc(x)
        assert hidden.min() >= -1.0
        assert hidden.max() <= 1.0

    def test_context_activation(self):
        """Context should be non-negative (ReLU)."""
        config = _small_config()
        enc = ContextEncoder(config)
        x = torch.randn(2, 3, 128, 128)
        _, context = enc(x)
        assert context.min() >= 0.0
