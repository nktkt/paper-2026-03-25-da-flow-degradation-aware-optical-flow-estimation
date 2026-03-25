# DA-Flow: Assumptions and Limitations

## Assumptions Made During Implementation

### Architecture Assumptions

1. **DiT4SR backbone dimensions**: The paper does not fully specify DiT4SR's exact configuration.
   We assume:
   - Hidden dimension: 768 (standard ViT-Base scale)
   - Number of transformer layers: 12
   - Attention heads: 12
   - Patch size: 2 (operating on VAE latent space at 1/8, producing 1/16 features)
   These are reasonable defaults for a DiT model but may differ from the actual DiT4SR.

2. **MM-DiT simplification**: The paper describes three modality streams (F_hq, F_lq, F_text).
   We implement HQ and LQ streams. Text conditioning is replaced with a learnable null embedding
   since the paper uses null prompts at inference anyway.

3. **VAE latent space**: The paper implies DiT4SR operates on VAE-encoded latents (standard in
   diffusion models). We include a lightweight VAE encoder stub but do not use a full pretrained
   VAE. In the real pipeline, a pretrained SD-VAE would encode input frames.

4. **DPT architecture**: We follow the standard DPT (Vision Transformers for Dense Prediction)
   design with a feature pyramid at scales (1, 1, 2, 2) as stated in the paper. The reassembly
   operation uses 1x1 convolutions and bilinear upsampling.

5. **Top-L layers for feature extraction**: The paper mentions extracting Q/K from "top-L layers
   with strongest correspondence quality." We default to L=4 (last 4 transformer layers) and
   aggregate via concatenation + projection.

6. **CNN Encoder**: We use a RAFT-style CNN encoder with residual blocks producing 256-dim
   features at 1/8 resolution, which is consistent with the paper's description.

### Training Assumptions

7. **Flow loss gamma**: The exponential decay factor gamma in the multi-scale flow loss is set
   to 0.8, following RAFT conventions. The paper does not specify this value.

8. **Diffusion loss**: We implement the velocity prediction loss as described. The diffusion
   timestep sampling follows a uniform distribution over [0, 1].

9. **Degradation pipeline**: We implement a simplified version with Gaussian blur, Gaussian noise,
   and JPEG compression. The full RealBasicVSR pipeline includes more complex degradations.

10. **Pseudo ground-truth**: In our training pipeline, we note that SEA-RAFT should generate
    pseudo GT from clean frames. For demo purposes, we use synthetic flow fields.

### Inference Assumptions

11. **Denoising steps**: The paper uses 10 denoising steps for feature extraction at inference.
    We use this as default but make it configurable.

12. **Refinement iterations**: 12 at training, 20 at inference (configurable).

## Known Limitations

1. **No pretrained weights**: DiT4SR weights are not publicly available. The model architecture
   is correct but will produce random outputs without proper training.

2. **Simplified degradation**: Our degradation pipeline is a subset of RealBasicVSR.

3. **Memory intensive**: Full spatio-temporal attention scales quadratically with frame count
   and spatial resolution. Testing requires small inputs.

4. **No VAE**: We use a lightweight convolutional encoder instead of a pretrained VAE for
   mapping images to latent space.

5. **Single-GPU only**: No distributed training support.

6. **No benchmark data**: Cannot evaluate on standard optical flow benchmarks without datasets.

## Verification Status

- [ ] Architecture matches paper description: **Implemented, not verified against original code**
- [ ] Training produces decreasing loss: **Can verify with synthetic data**
- [ ] Output flow has correct format: **Verified via unit tests**
- [ ] Correlation volume is correct: **Verified via unit tests**
- [ ] Spatio-temporal attention lifts correctly: **Verified via unit tests**
