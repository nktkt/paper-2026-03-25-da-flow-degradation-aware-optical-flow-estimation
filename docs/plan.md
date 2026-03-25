# DA-Flow: Implementation Plan

## Summary

**Paper:** DA-Flow: Degradation-Aware Optical Flow Estimation with Diffusion Models (arXiv: 2603.23499)
**Authors:** Jaewon Min et al. (KAIST AI, Hanwha Systems)

DA-Flow addresses optical flow estimation under real-world degradations (blur, noise, compression).
The key insight is that intermediate representations of image-restoration diffusion models (DiT4SR)
are corruption-aware but lack temporal awareness. By lifting the diffusion model to attend across
adjacent frames via full spatio-temporal attention, the resulting features gain zero-shot
correspondence capabilities. These diffusion features are fused with CNN features within a
RAFT-based iterative refinement framework.

**Pipeline:** `M_theta = U . C . (Up(D_phi), E)`
- `D_phi`: Lifted diffusion model (degradation-aware features at 1/16 resolution)
- `Up`: Learnable DPT-based upsampling (to 1/8 resolution)
- `E`: CNN feature encoder (1/8 resolution)
- `C`: Correlation operator (4D cost volume)
- `U`: GRU-based iterative update operator (RAFT-style)

## MVP Scope

### In Scope (What We Implement)
1. **Full model architecture** as described in the paper:
   - Diffusion feature extractor with spatio-temporal attention lifting
   - DPT-based upsampling with 3 heads (query, key, context)
   - CNN feature encoder (RAFT-style)
   - 4D correlation volume computation with lookup
   - GRU-based iterative update operator
2. **Feature fusion** via channel concatenation
3. **Training pipeline** with:
   - Multi-scale flow loss with exponential decay
   - Synthetic degradation pipeline (blur, noise, compression)
   - Pseudo ground-truth flow generation concept
4. **Inference pipeline** with synthetic demo data
5. **Unit tests** for all components
6. **Integration test** for full forward pass

### Intentionally Omitted (Non-Goals)
1. **Pre-trained DiT4SR weights** - not publicly available; we implement the architecture
   with a simplified DiT backbone that follows the same design
2. **YouHQ dataset** - proprietary; we use synthetic data for demos
3. **SEA-RAFT pseudo GT generation** - requires SEA-RAFT weights; we document this
4. **Full benchmark evaluation** on Sintel/Spring/TartanAir - requires datasets and pretrained weights
5. **RealBasicVSR degradation pipeline** - we implement a simplified version
6. **Multi-GPU distributed training** - single-GPU training loop only
7. **Video restoration application** - downstream task, out of scope

## Architecture

### Module Hierarchy

```
DAFlow (main model)
├── DiffusionFeatureExtractor
│   ├── PatchEmbed (image to patch tokens)
│   ├── TimestepEmbedding
│   ├── SpatioTemporalTransformerBlock x N
│   │   ├── LayerNorm
│   │   ├── MultiHeadSelfAttention (full spatio-temporal)
│   │   ├── FeedForward (MLP)
│   │   └── AdaLN modulation
│   └── Feature extraction from top-L layers (Q, K)
├── DPTUpsampler
│   ├── DPTHead_Q (query features, channel c)
│   ├── DPTHead_K (key features, channel c)
│   └── DPTHead_ctx (context features, channel c')
├── CNNEncoder (convolutional, 1/8 resolution)
│   ├── ResidualBlock x N
│   └── Output: feature maps at H/8 x W/8
├── CorrelationVolume
│   ├── Build 4D cost volume
│   └── Correlation lookup with radius
└── UpdateBlock (GRU-based, RAFT-style)
    ├── MotionEncoder
    ├── ConvGRU
    └── FlowHead
```

### Key Dimensions
- Input: RGB frames (B, 3, H, W)
- CNN features: (B, c_cnn, H/8, W/8), c_cnn=256
- Diffusion features: (B, c_diff, H/16, W/16), upsampled to (B, c, H/8, W/8)
- Fused features: (B, c_cnn + c, H/8, W/8)
- Context: (B, c_cnn + c', H/8, W/8)
- Flow output: (B, 2, H, W)
- Refinement iterations: 12 (train), 20 (inference)

## File Plan

```
da_flow/
├── __init__.py
├── model/
│   ├── __init__.py
│   ├── da_flow.py          # Main DAFlow model
│   ├── diffusion.py        # DiffusionFeatureExtractor with spatio-temporal attention
│   ├── dpt.py              # DPT upsampling heads
│   ├── encoder.py          # CNN feature encoder
│   ├── corr.py             # Correlation volume
│   ├── update.py           # GRU update block
│   └── utils.py            # Shared utilities
├── data/
│   ├── __init__.py
│   ├── degradation.py      # Synthetic degradation pipeline
│   └── dataset.py          # Dataset class for frame pairs
├── train.py                # Training script
├── inference.py            # Inference script
└── config.py               # Configuration dataclass

tests/
├── __init__.py
├── test_diffusion.py
├── test_dpt.py
├── test_encoder.py
├── test_corr.py
├── test_update.py
├── test_da_flow.py         # Integration test
└── test_degradation.py

docs/
├── plan.md
├── assumptions.md
└── review.md

examples/
└── demo.py                 # Demo with synthetic data
```

## Test Plan

1. **Unit Tests:**
   - DiffusionFeatureExtractor: correct output shapes, spatio-temporal attention lifts correctly
   - DPTUpsampler: 3 heads output correct resolutions and channels
   - CNNEncoder: correct downsampling factor and channel dimensions
   - CorrelationVolume: correct 4D volume shape, lookup produces expected output
   - UpdateBlock: GRU state update, flow delta prediction
   - Degradation pipeline: outputs valid degraded images

2. **Integration Test:**
   - Full DAFlow forward pass with random input
   - Verify output flow shape matches input spatial dimensions
   - Verify iterative refinement produces sequence of flow predictions
   - Verify gradient flow through entire model

3. **Quality Checks:**
   - `ruff` for linting
   - `mypy` for type checking (best effort)
   - No security issues (no secrets, no unsafe ops)

## Risks

1. **DiT4SR architecture details** - The exact DiT4SR architecture (number of layers, hidden dims,
   attention heads) is not fully specified. We use reasonable defaults based on standard DiT models.
2. **MM-DiT triple modality** - The paper describes 3 token streams (F_hq, F_lq, F_text). We
   implement a simplified version with HQ and LQ streams (text conditioning is secondary).
3. **DPT head specifics** - Exact DPT architecture details (which layers to tap, reassemble ops)
   are inferred from the DPT literature.
4. **Memory requirements** - Full spatio-temporal attention over all frames is O(F^2 * T^2) which
   is very expensive. Our implementation will work but may require small resolutions for testing.

## Explicit Non-Goals

- Reproducing exact numerical results from the paper
- Supporting the full RealBasicVSR degradation pipeline
- Multi-GPU or distributed training
- Video restoration downstream application
- Benchmark evaluation on Sintel/Spring/TartanAir
- Loading or using pre-trained DiT4SR weights
