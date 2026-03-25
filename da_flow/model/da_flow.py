"""DA-Flow: Main model combining all components.

Pipeline: M_theta = U . C . (Up(D_phi), E)
- D_phi: Lifted diffusion model (degradation-aware features)
- Up: DPT-based upsampling
- E: CNN feature encoder
- C: Correlation operator (4D cost volume)
- U: GRU-based iterative update operator
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from da_flow.config import DAFlowConfig
from da_flow.model.corr import CorrelationVolume
from da_flow.model.diffusion import DiffusionFeatureExtractor
from da_flow.model.dpt import DPTUpsampler
from da_flow.model.encoder import CNNEncoder, ContextEncoder
from da_flow.model.update import UpdateBlock


class DAFlow(nn.Module):
    """DA-Flow: Degradation-Aware Optical Flow with Diffusion Models.

    Fuses degradation-aware diffusion features with CNN features within a
    RAFT-based iterative refinement framework for robust optical flow
    estimation under real-world corruptions.
    """

    def __init__(self, config: DAFlowConfig | None = None) -> None:
        super().__init__()
        self.config = config or DAFlowConfig()

        # Components
        self.diffusion = DiffusionFeatureExtractor(self.config)
        self.dpt = DPTUpsampler(self.config)
        self.cnn_encoder = CNNEncoder(self.config)
        self.context_encoder = ContextEncoder(self.config)
        self.update_block = UpdateBlock(self.config)

    def forward(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        iters: int | None = None,
        flow_init: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Estimate optical flow from image1 to image2.

        Args:
            image1: (B, 3, H, W) query/source frame (potentially degraded)
            image2: (B, 3, H, W) key/target frame (potentially degraded)
            iters: Number of refinement iterations (default: train_iters or eval_iters)
            flow_init: (B, 2, H/8, W/8) optional initial flow

        Returns:
            flow_predictions: List of (B, 2, H, W) flow predictions at each iteration
        """
        B = image1.shape[0]
        H, W = image1.shape[2:]

        if iters is None:
            iters = self.config.train_iters if self.training else self.config.eval_iters

        # --- Step 1: Extract diffusion features ---
        # Stack frames: (B, 2, 3, H, W)
        frames = torch.stack([image1, image2], dim=1)
        diff_q, diff_k, Hp, Wp = self.diffusion(frames)
        # diff_q, diff_k: (B*2, D, Hp, Wp) -- features for all frames

        # Separate frame features: (B, D, Hp, Wp) each
        diff_q1 = diff_q[0::2]  # frame 1 query features
        diff_k2 = diff_k[1::2]  # frame 2 key features
        diff_ctx = diff_q[0::2]  # context from frame 1

        # --- Step 2: DPT upsampling ---
        # Create list of layer features (we treat single feature as multi-layer input)
        # In a full implementation, we'd collect features from each transformer layer
        # Here we tile to simulate multiple layers
        layer_feats_q = [diff_q1] * self.config.diff_top_l
        layer_feats_k = [diff_k2] * self.config.diff_top_l
        layer_feats_ctx = [diff_ctx] * self.config.diff_top_l

        dpt_q1, _, _ = self.dpt(layer_feats_q)   # (B, dpt_feat_dim, H/8, W/8)
        _, dpt_k2, _ = self.dpt(layer_feats_k)    # (B, dpt_feat_dim, H/8, W/8)
        _, _, dpt_ctx = self.dpt(layer_feats_ctx)  # (B, dpt_ctx_dim, H/8, W/8)

        # Ensure spatial dimensions match (align to H/8 x W/8)
        Hf, Wf = H // 8, W // 8
        dpt_q1 = _resize_to(dpt_q1, Hf, Wf)
        dpt_k2 = _resize_to(dpt_k2, Hf, Wf)
        dpt_ctx = _resize_to(dpt_ctx, Hf, Wf)

        # --- Step 3: CNN features ---
        cnn_feat1 = self.cnn_encoder(image1)  # (B, cnn_dim, H/8, W/8)
        cnn_feat2 = self.cnn_encoder(image2)  # (B, cnn_dim, H/8, W/8)

        # --- Step 4: Feature fusion via concatenation ---
        fused_q = torch.cat([cnn_feat1, dpt_q1], dim=1)  # (B, cnn+dpt, H/8, W/8)
        fused_k = torch.cat([cnn_feat2, dpt_k2], dim=1)  # (B, cnn+dpt, H/8, W/8)

        # --- Step 5: Context for update block ---
        hidden0, ctx_cnn = self.context_encoder(image1)
        # ctx_cnn already has cdim = dpt_ctx_dim + cnn_output_dim
        # We add diffusion context info
        fused_ctx = ctx_cnn + _resize_to(
            torch.cat([dpt_ctx, torch.zeros(B, self.config.cnn_output_dim, dpt_ctx.shape[2], dpt_ctx.shape[3], device=dpt_ctx.device)], dim=1),
            Hf, Wf,
        )

        # --- Step 6: Build correlation volume ---
        corr_volume = CorrelationVolume(
            fused_q, fused_k, num_levels=self.config.corr_num_levels
        )

        # --- Step 7: Iterative refinement ---
        flow = flow_init if flow_init is not None else torch.zeros(
            B, 2, Hf, Wf, device=image1.device
        )
        hidden = hidden0

        flow_predictions: list[torch.Tensor] = []

        for _ in range(iters):
            flow = flow.detach()  # Detach from graph for memory efficiency

            # Correlation lookup around current flow
            corr_feat = corr_volume.lookup(flow, radius=self.config.corr_radius)

            # Update
            hidden, delta_flow = self.update_block(hidden, fused_ctx, corr_feat, flow)
            flow = flow + delta_flow

            # Upsample to full resolution
            flow_up = _upsample_flow(flow, H, W)
            flow_predictions.append(flow_up)

        return flow_predictions


def _resize_to(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Resize spatial dimensions if needed."""
    if x.shape[2] != h or x.shape[3] != w:
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=True)
    return x


def _upsample_flow(
    flow: torch.Tensor, target_h: int, target_w: int
) -> torch.Tensor:
    """Upsample flow field to target resolution, scaling magnitude accordingly."""
    _, _, h, w = flow.shape
    flow_up = F.interpolate(
        flow, size=(target_h, target_w), mode="bilinear", align_corners=True
    )
    # Scale flow magnitude by upsample factor
    flow_up[:, 0] *= target_w / w
    flow_up[:, 1] *= target_h / h
    return flow_up
