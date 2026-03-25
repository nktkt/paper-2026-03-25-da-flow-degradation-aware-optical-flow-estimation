"""Demo: DA-Flow forward pass with synthetic data.

Demonstrates:
1. Creating a DA-Flow model
2. Generating synthetic degraded frame pairs
3. Running inference to estimate optical flow
4. Computing error metrics against ground truth
"""

from __future__ import annotations

import torch

from da_flow.config import DAFlowConfig
from da_flow.data.dataset import SyntheticFlowDataset
from da_flow.model.da_flow import DAFlow


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    # Use small config for demo
    config = DAFlowConfig(
        diff_hidden_dim=128,
        diff_num_layers=4,
        diff_num_heads=4,
        diff_top_l=2,
        dpt_feature_dim=64,
        dpt_context_dim=32,
        cnn_output_dim=64,
        update_hidden_dim=64,
        corr_num_levels=2,
        train_iters=4,
        eval_iters=6,
        num_denoise_steps=2,
    )

    print("Creating model...")
    model = DAFlow(config).to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Generate synthetic data
    print("\nGenerating synthetic frame pair...")
    dataset = SyntheticFlowDataset(
        size=1, height=128, width=128, max_displacement=5.0
    )
    sample = dataset[0]

    image1 = sample["image1"].unsqueeze(0).to(device)
    image2 = sample["image2"].unsqueeze(0).to(device)
    flow_gt = sample["flow"].unsqueeze(0).to(device)

    print(f"  Image1 shape: {image1.shape}")
    print(f"  Image2 shape: {image2.shape}")
    print(f"  GT flow shape: {flow_gt.shape}")
    print(f"  GT flow range: [{flow_gt.min():.2f}, {flow_gt.max():.2f}]")

    # Forward pass
    print("\nRunning DA-Flow inference...")
    with torch.no_grad():
        flow_preds = model(image1, image2)

    print(f"  Number of iterations: {len(flow_preds)}")
    print(f"  Output flow shape: {flow_preds[-1].shape}")

    # Compute metrics
    final_flow = flow_preds[-1]
    epe = torch.sqrt(((final_flow - flow_gt) ** 2).sum(dim=1)).mean().item()
    print(f"\n  End-Point Error (EPE): {epe:.4f}")
    print("  (Note: model is untrained, EPE will be high)")

    # Show progression of flow quality across iterations
    print("\n  EPE per iteration:")
    for i, pred in enumerate(flow_preds):
        iter_epe = torch.sqrt(((pred - flow_gt) ** 2).sum(dim=1)).mean().item()
        print(f"    Iter {i+1}: {iter_epe:.4f}")

    print("\nDemo complete.")


if __name__ == "__main__":
    main()
