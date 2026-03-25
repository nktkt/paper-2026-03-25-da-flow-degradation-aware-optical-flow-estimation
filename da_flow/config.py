"""Configuration for DA-Flow model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DAFlowConfig:
    """Configuration for the DA-Flow model.

    Attributes:
        # Diffusion feature extractor
        diff_hidden_dim: Hidden dimension of the diffusion transformer.
        diff_num_layers: Number of transformer layers.
        diff_num_heads: Number of attention heads.
        diff_patch_size: Patch size for tokenization (on latent space).
        diff_top_l: Number of top layers to extract features from.
        latent_channels: Number of channels in the VAE latent space.

        # DPT upsampler
        dpt_feature_dim: Output channel dimension for Q/K heads.
        dpt_context_dim: Output channel dimension for context head.

        # CNN encoder
        cnn_output_dim: Output channels of the CNN encoder.
        cnn_downsample_factor: Spatial downsampling factor of CNN encoder.

        # Correlation
        corr_radius: Radius for correlation lookup.
        corr_num_levels: Number of correlation pyramid levels.

        # Update block
        update_hidden_dim: Hidden dimension of the GRU update block.

        # Training
        train_iters: Number of refinement iterations during training.
        eval_iters: Number of refinement iterations during evaluation.
        flow_loss_gamma: Exponential decay for multi-scale flow loss.

        # Diffusion inference
        num_denoise_steps: Number of denoising steps for feature extraction.
    """

    # Diffusion feature extractor
    diff_hidden_dim: int = 768
    diff_num_layers: int = 12
    diff_num_heads: int = 12
    diff_patch_size: int = 2
    diff_top_l: int = 4
    latent_channels: int = 4

    # DPT upsampler
    dpt_feature_dim: int = 256
    dpt_context_dim: int = 128

    # CNN encoder
    cnn_output_dim: int = 256
    cnn_downsample_factor: int = 8

    # Correlation
    corr_radius: int = 4
    corr_num_levels: int = 4

    # Update block
    update_hidden_dim: int = 128

    # Training
    train_iters: int = 12
    eval_iters: int = 20
    flow_loss_gamma: float = 0.8

    # Diffusion
    num_denoise_steps: int = 10

    @property
    def corr_channels(self) -> int:
        """Number of channels in the correlation lookup output."""
        return self.corr_num_levels * (2 * self.corr_radius + 1) ** 2
