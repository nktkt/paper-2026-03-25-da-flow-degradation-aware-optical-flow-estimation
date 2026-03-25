"""Tests for DPT upsampling heads."""

import torch

from da_flow.config import DAFlowConfig
from da_flow.model.dpt import DPTHead, DPTUpsampler


def _small_config() -> DAFlowConfig:
    return DAFlowConfig(
        diff_hidden_dim=64,
        diff_top_l=2,
        dpt_feature_dim=32,
        dpt_context_dim=16,
    )


class TestDPTHead:
    def test_output_shape(self):
        head = DPTHead(in_dim=64, hidden_dim=32, out_dim=16, num_layers=2)
        feats = [torch.randn(2, 64, 8, 8), torch.randn(2, 64, 8, 8)]
        out = head(feats)
        # 2x upsample: 8 -> 16
        assert out.shape == (2, 16, 16, 16)

    def test_single_layer(self):
        head = DPTHead(in_dim=64, hidden_dim=32, out_dim=16, num_layers=1)
        feats = [torch.randn(2, 64, 8, 8)]
        out = head(feats)
        assert out.shape == (2, 16, 16, 16)


class TestDPTUpsampler:
    def test_three_heads(self):
        config = _small_config()
        upsampler = DPTUpsampler(config)
        layer_feats = [torch.randn(2, 64, 8, 8)] * 2
        q, k, ctx = upsampler(layer_feats)
        assert q.shape == (2, 32, 16, 16)
        assert k.shape == (2, 32, 16, 16)
        assert ctx.shape == (2, 16, 16, 16)

    def test_gradients(self):
        config = _small_config()
        upsampler = DPTUpsampler(config)
        feats = [torch.randn(2, 64, 8, 8, requires_grad=True)] * 2
        q, k, ctx = upsampler(feats)
        (q.sum() + k.sum() + ctx.sum()).backward()
        assert feats[0].grad is not None
