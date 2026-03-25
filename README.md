# DA-Flow: Degradation-Aware Optical Flow Estimation with Diffusion Models

An unofficial PyTorch implementation of the DA-Flow architecture from the paper
"DA-Flow: Degradation-Aware Optical Flow Estimation with Diffusion Models"
(arXiv: 2603.23499) by Jaewon Min et al. (KAIST AI, Hanwha Systems).

## What This Project Implements

DA-Flow is a hybrid architecture that fuses degradation-aware diffusion features
with convolutional features within a RAFT-based iterative refinement framework
for robust optical flow estimation under real-world corruptions (blur, noise,
compression artifacts).

**Pipeline:** `M_theta = U . C . (Up(D_phi), E)`

- **D_phi** — Lifted diffusion transformer with full spatio-temporal attention
  across adjacent frames (degradation-aware features at 1/16 resolution)
- **Up** — DPT-based upsampling with 3 heads (query, key, context) to 1/8 resolution
- **E** — RAFT-style CNN feature encoder at 1/8 resolution
- **C** — 4D correlation volume with multi-level pyramid lookup
- **U** — GRU-based iterative update operator (RAFT-style)

## Relation to the Original Paper

This is a **structural reimplementation** of the architecture described in the paper.
It includes:

- Full model architecture as described
- Spatio-temporal attention lifting mechanism
- Feature fusion via channel concatenation
- Multi-scale flow loss with exponential decay
- Training and inference pipelines with synthetic data

**Intentionally omitted:**
- Pre-trained DiT4SR weights (not publicly available)
- YouHQ dataset and RealBasicVSR degradation pipeline
- SEA-RAFT pseudo ground-truth generation
- Full benchmark evaluation on Sintel/Spring/TartanAir
- Multi-GPU distributed training

## Project Structure

```
da_flow/
├── config.py              # Configuration dataclass
├── model/
│   ├── da_flow.py         # Main DAFlow model
│   ├── diffusion.py       # Diffusion feature extractor (spatio-temporal attention)
│   ├── dpt.py             # DPT upsampling heads
│   ├── encoder.py         # CNN feature encoder + context encoder
│   ├── corr.py            # Correlation volume with pyramid lookup
│   ├── update.py          # GRU iterative update block
│   └── utils.py           # Shared utilities (ResidualBlock, ConvGRU)
├── data/
│   ├── degradation.py     # Synthetic degradation pipeline
│   └── dataset.py         # Synthetic flow dataset
├── train.py               # Training script
└── inference.py           # Inference script

tests/                     # Unit and integration tests (37 tests)
examples/demo.py           # Demo with synthetic data
docs/                      # Plan, assumptions, and review
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0.0
- NumPy >= 1.24.0

Optional (for visualization):
- Pillow >= 10.0
- torchvision >= 0.15.0

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

### Demo (synthetic data)

```bash
python examples/demo.py
```

### Training (synthetic data)

```bash
python -m da_flow.train --steps 100 --batch-size 2 --image-size 128 --denoise-steps 2
```

### Inference

```bash
python -m da_flow.inference --image1 path/to/frame1.png --image2 path/to/frame2.png --output flow.npy
```

### Programmatic Usage

```python
import torch
from da_flow import DAFlow
from da_flow.config import DAFlowConfig

config = DAFlowConfig(num_denoise_steps=2, eval_iters=12)
model = DAFlow(config)
model.eval()

image1 = torch.randn(1, 3, 256, 256)
image2 = torch.randn(1, 3, 256, 256)

with torch.no_grad():
    flow_predictions = model(image1, image2)
    # flow_predictions[-1] is the final flow: (1, 2, 256, 256)
```

## Example Output

```
Running on: cpu
Creating model...
Model parameters: 21,064,518

Running DA-Flow inference...
  Number of iterations: 6
  Output flow shape: torch.Size([1, 2, 128, 128])

  EPE per iteration:
    Iter 1: 5.1614
    Iter 2: 4.5387
    Iter 3: 3.9859
    Iter 4: 3.4673
    Iter 5: 2.9723
    Iter 6: 2.5058
```

Note: The model is untrained in this example, so EPE is high.

## Testing

```bash
python -m pytest tests/ -v
```

All 37 tests cover:
- Diffusion feature extractor (latent encoder, patch embed, spatio-temporal attention)
- DPT upsampling heads (3-head output, gradients)
- CNN encoder (downsampling, activations)
- Correlation volume (pyramid, lookup, self-correlation)
- GRU update block (motion encoder, flow head)
- Full model integration (forward pass, shapes, gradient flow, finiteness)
- Degradation pipeline (blur, noise, JPEG approximation)

## Limitations

1. **No pretrained weights** — DiT4SR weights are not publicly available. The model
   produces random outputs without training.
2. **Simplified diffusion backbone** — Uses a lightweight convolutional encoder instead
   of a pretrained VAE. Exact DiT4SR configuration is approximated.
3. **Simplified degradation** — Implements a subset of RealBasicVSR (Gaussian blur,
   noise, JPEG approximation).
4. **Memory intensive** — Full spatio-temporal attention scales O(F^2 * T^2). Large
   inputs may require significant memory.
5. **Single-GPU only** — No distributed training support.

## Future Work

- Integrate pretrained DiT4SR weights when released
- Implement full RealBasicVSR degradation pipeline
- Add SEA-RAFT pseudo ground-truth generation
- Benchmark evaluation on Sintel, Spring, TartanAir
- Multi-GPU training with DDP
- Flash attention for efficient spatio-temporal attention

## Disclaimer

This is an **unofficial implementation** created for educational and research purposes.
It is not affiliated with or endorsed by the original authors. The implementation is
based on the publicly available paper and may differ from the official code. For the
official implementation, see https://github.com/cvlab-kaist/DA-Flow (when available).
