"""Diffusion feature extractor with spatio-temporal attention lifting.

Implements a simplified DiT4SR-style backbone that extracts degradation-aware
features from corrupted frame pairs. The key innovation is "lifting" the model
to attend across adjacent frames via full spatio-temporal attention.

Architecture:
- Lightweight convolutional encoder maps RGB -> latent space (replaces VAE)
- Patch embedding tokenizes latent maps
- Transformer blocks with full spatio-temporal attention across frames
- Features extracted from top-L layers (Q, K projections)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from da_flow.config import DAFlowConfig


class LatentEncoder(nn.Module):
    """Lightweight convolutional encoder replacing VAE.

    Maps RGB images to a latent space at 1/8 resolution with `latent_channels`
    channels, mimicking a VAE encoder's output shape.
    """

    def __init__(self, latent_channels: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, latent_channels, 3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PatchEmbed(nn.Module):
    """Convert latent feature maps to patch token sequences."""

    def __init__(self, patch_size: int, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Returns (tokens, h_patches, w_patches)."""
        x = self.proj(x)
        B, C, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, T, C) where T = Hp * Wp
        return x, Hp, Wp


class TimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding followed by MLP."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
        )
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class AdaLNModulation(nn.Module):
    """Adaptive Layer Normalization modulation from DiT."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, ...]:
        c = self.silu(c)
        params = self.linear(c).unsqueeze(1)  # (B, 1, 6*dim)
        return params.chunk(6, dim=-1)


class SpatioTemporalTransformerBlock(nn.Module):
    """Transformer block with full spatio-temporal attention.

    When processing multiple frames, tokens from all frames are concatenated
    along the sequence dimension so that attention spans both space and time.
    AdaLN-Zero modulation conditions on diffusion timestep.
    """

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.adaln = AdaLNModulation(dim)

        self.attn = nn.MultiheadAttention(
            dim, num_heads, batch_first=True
        )
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, S, D) token sequence (may span multiple frames + modalities)
            c: (B, D) timestep conditioning
        """
        shift_msa, scale_msa, gate_msa, shift_ff, scale_ff, gate_ff = self.adaln(c)

        # Pre-norm + modulate
        h = self.norm1(x) * (1 + scale_msa) + shift_msa
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa * h

        h = self.norm2(x) * (1 + scale_ff) + shift_ff
        h = self.ff(h)
        x = x + gate_ff * h

        return x


class DiffusionFeatureExtractor(nn.Module):
    """Extracts degradation-aware features using a lifted diffusion transformer.

    The lifting procedure reshapes per-frame tokens into cross-frame sequences,
    enabling full spatio-temporal attention. Features (Q, K) are extracted from
    the top-L transformer layers for correspondence estimation.

    Following the paper's MM-DiT design, we process two modality streams:
    - HQ stream: denoising latent state
    - LQ stream: degraded input conditioning
    These are concatenated along the sequence dimension for joint attention.
    """

    def __init__(self, config: DAFlowConfig) -> None:
        super().__init__()
        self.config = config
        dim = config.diff_hidden_dim

        self.latent_encoder = LatentEncoder(config.latent_channels)
        self.patch_embed_hq = PatchEmbed(config.diff_patch_size, config.latent_channels, dim)
        self.patch_embed_lq = PatchEmbed(config.diff_patch_size, config.latent_channels, dim)
        self.timestep_embed = TimestepEmbedding(dim)

        # Modality embeddings (to distinguish HQ and LQ streams)
        self.modality_embed = nn.Parameter(torch.randn(2, 1, dim) * 0.02)

        self.blocks = nn.ModuleList(
            [
                SpatioTemporalTransformerBlock(dim, config.diff_num_heads)
                for _ in range(config.diff_num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(dim)

        # Project aggregated top-L features to output Q and K
        self.proj_q = nn.Linear(dim * config.diff_top_l, dim)
        self.proj_k = nn.Linear(dim * config.diff_top_l, dim)

    def _add_noise(
        self, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Flow matching interpolation: z_t = (1-t)*eps + t*z."""
        eps = torch.randn_like(z)
        t_expand = t[:, None, None, None]
        return (1 - t_expand) * eps + t_expand * z

    def _extract_features(
        self,
        frames_lq: torch.Tensor,
        num_denoise_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Run denoising and extract Q/K features from top-L layers.

        Args:
            frames_lq: (B, F, 3, H, W) degraded input frames
            num_denoise_steps: Number of denoising steps

        Returns:
            q_feats: (B*F, T, D) query features per frame
            k_feats: (B*F, T, D) key features per frame
            Hp, Wp: patch grid dimensions
        """
        B, NF, C, H, W = frames_lq.shape  # NF = number of frames

        # Encode to latent space
        lq_flat = frames_lq.reshape(B * NF, C, H, W)
        z_lq = self.latent_encoder(lq_flat)  # (B*NF, lc, H/8, W/8)

        # Patch embed LQ (conditioning)
        lq_tokens, Hp, Wp = self.patch_embed_lq(z_lq)  # (B*NF, T, D)
        T = lq_tokens.shape[1]

        # Initialize noise for HQ stream
        z_hq = torch.randn_like(z_lq)

        # Iterative denoising
        timesteps = torch.linspace(0, 1, num_denoise_steps + 1, device=frames_lq.device)

        for step in range(num_denoise_steps):
            t_val = timesteps[step].expand(B * NF)
            t_emb = self.timestep_embed(t_val)  # (B*NF, D)

            hq_tokens, _, _ = self.patch_embed_hq(z_hq)  # (B*NF, T, D)

            # Add modality embeddings
            hq_mod = hq_tokens + self.modality_embed[0]
            lq_mod = lq_tokens + self.modality_embed[1]

            # Lifting: reshape from (B*NF, T, D) to (B, NF*T, D) per modality
            hq_lifted = hq_mod.reshape(B, NF * T, -1)
            lq_lifted = lq_mod.reshape(B, NF * T, -1)
            t_emb_lifted = t_emb.reshape(B, NF, -1).mean(dim=1)  # (B, D)

            # Concatenate modalities for joint attention: (B, 2*NF*T, D)
            joint = torch.cat([hq_lifted, lq_lifted], dim=1)

            # Forward through transformer blocks, collect top-L layer outputs
            top_l_feats: list[torch.Tensor] = []
            for i, block in enumerate(self.blocks):
                joint = block(joint, t_emb_lifted)
                if i >= len(self.blocks) - self.config.diff_top_l:
                    # Extract HQ stream features only (first NF*T tokens)
                    top_l_feats.append(joint[:, : NF * T, :])

            # Update z_hq using predicted velocity (simplified euler step)
            hq_out = self.final_norm(joint[:, : NF * T, :])
            hq_out = hq_out.reshape(B * NF, T, -1)

            # Reconstruct spatial and convert back to latent-like format
            # (simplified: use linear projection back to patch space)
            dt = timesteps[step + 1] - timesteps[step]
            # Simple Euler update in token space -> project back to spatial
            hq_spatial = hq_out.transpose(1, 2).reshape(
                B * NF, self.config.diff_hidden_dim, Hp, Wp
            )
            # Lightweight projection from hidden_dim back to latent_channels
            if not hasattr(self, "_to_latent"):
                self._to_latent = nn.Conv2d(
                    self.config.diff_hidden_dim,
                    self.config.latent_channels,
                    1,
                ).to(hq_spatial.device)
            velocity = self._to_latent(hq_spatial)
            # Upsample velocity from patch resolution (Hp, Wp) to latent resolution
            if velocity.shape[-2:] != z_hq.shape[-2:]:
                velocity = torch.nn.functional.interpolate(
                    velocity, size=z_hq.shape[-2:], mode="bilinear", align_corners=True
                )
            z_hq = z_hq + dt * velocity

        # Aggregate top-L features
        stacked = torch.cat(top_l_feats, dim=-1)  # (B, NF*T, D*L)

        # Un-lift: (B, NF*T, D*L) -> (B*NF, T, D*L)
        stacked = stacked.reshape(B * NF, T, -1)

        q_feats = self.proj_q(stacked)  # (B*NF, T, D)
        k_feats = self.proj_k(stacked)  # (B*NF, T, D)

        return q_feats, k_feats, Hp, Wp

    def forward(
        self,
        frames_lq: torch.Tensor,
        num_denoise_steps: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Extract degradation-aware Q and K features.

        Args:
            frames_lq: (B, F, 3, H, W) degraded frames (F >= 2)
            num_denoise_steps: Override number of denoising steps

        Returns:
            q_feats: (B*F, D, Hp, Wp) query features per frame in spatial format
            k_feats: (B*F, D, Hp, Wp) key features per frame in spatial format
            Hp, Wp: spatial dimensions of feature maps
        """
        steps = num_denoise_steps or self.config.num_denoise_steps
        q, k, Hp, Wp = self._extract_features(frames_lq, steps)

        # Reshape to spatial: (B*F, T, D) -> (B*F, D, Hp, Wp)
        BF = q.shape[0]
        D = q.shape[2]
        q = q.transpose(1, 2).reshape(BF, D, Hp, Wp)
        k = k.transpose(1, 2).reshape(BF, D, Hp, Wp)

        return q, k, Hp, Wp
