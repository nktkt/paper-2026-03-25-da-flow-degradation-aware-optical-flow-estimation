"""Training script for DA-Flow.

Implements the training loop with:
- Multi-scale flow loss with exponential decay (Eq. from paper)
- Synthetic data generation with degradation pipeline
- Basic logging and checkpointing

LIMITATION: This uses synthetic data and a simplified diffusion backbone.
For full reproduction, one would need:
1. YouHQ dataset with RealBasicVSR degradation
2. Pre-trained DiT4SR weights
3. SEA-RAFT for pseudo ground-truth generation
4. Multi-GPU training on 4x H100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from da_flow.config import DAFlowConfig
from da_flow.data.dataset import SyntheticFlowDataset
from da_flow.model.da_flow import DAFlow


def flow_loss(
    flow_preds: list[torch.Tensor],
    flow_gt: torch.Tensor,
    gamma: float = 0.8,
) -> torch.Tensor:
    """Multi-scale flow loss with exponential decay.

    L_flow = sum_{i=1}^{M} gamma^{M-i} * ||f^(i) - f*||_1

    Later iterations are weighted more heavily.

    Args:
        flow_preds: List of M flow predictions (B, 2, H, W)
        flow_gt: Ground truth flow (B, 2, H, W)
        gamma: Exponential decay factor
    """
    M = len(flow_preds)
    total_loss = torch.tensor(0.0, device=flow_gt.device)

    for i, pred in enumerate(flow_preds):
        weight = gamma ** (M - 1 - i)
        total_loss = total_loss + weight * F.l1_loss(pred, flow_gt)

    return total_loss


def train(
    config: DAFlowConfig,
    num_steps: int = 1000,
    batch_size: int = 2,
    lr: float = 5e-5,
    output_dir: str = "checkpoints",
    log_interval: int = 10,
    save_interval: int = 500,
    image_size: int = 128,
    num_denoise_steps: int = 2,
) -> None:
    """Run training loop.

    Args:
        config: Model configuration
        num_steps: Number of training steps
        batch_size: Batch size
        lr: Learning rate
        output_dir: Directory for checkpoints
        log_interval: Steps between log messages
        save_interval: Steps between checkpoint saves
        image_size: Training image size (use small for testing)
        num_denoise_steps: Denoising steps (reduce for faster training)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    # Override config for faster training
    config.num_denoise_steps = num_denoise_steps

    model = DAFlow(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    dataset = SyntheticFlowDataset(
        size=max(num_steps * batch_size, 1000),
        height=image_size,
        width=image_size,
        max_displacement=5.0,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    model.train()
    step = 0
    epoch = 0

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training for {num_steps} steps, batch_size={batch_size}")

    while step < num_steps:
        epoch += 1
        for batch in loader:
            if step >= num_steps:
                break

            image1 = batch["image1"].to(device)
            image2 = batch["image2"].to(device)
            flow_gt = batch["flow"].to(device)

            optimizer.zero_grad()
            flow_preds = model(image1, image2, iters=config.train_iters)
            loss = flow_loss(flow_preds, flow_gt, gamma=config.flow_loss_gamma)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if step % log_interval == 0:
                epe = F.l1_loss(flow_preds[-1], flow_gt).item()
                print(
                    f"Step {step:>6d} | Loss: {loss.item():.4f} | "
                    f"EPE: {epe:.4f}"
                )

            if step > 0 and step % save_interval == 0:
                ckpt_path = Path(output_dir) / f"da_flow_step{step}.pt"
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": config,
                    },
                    ckpt_path,
                )
                print(f"Saved checkpoint to {ckpt_path}")

            step += 1

    # Final save
    final_path = Path(output_dir) / "da_flow_final.pt"
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        final_path,
    )
    print(f"Training complete. Final checkpoint: {final_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DA-Flow")
    parser.add_argument("--steps", type=int, default=1000, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--image-size", type=int, default=128, help="Image size")
    parser.add_argument(
        "--denoise-steps", type=int, default=2,
        help="Denoising steps (reduce for faster training)",
    )
    parser.add_argument("--train-iters", type=int, default=6, help="Refinement iters")
    args = parser.parse_args()

    config = DAFlowConfig(train_iters=args.train_iters)
    train(
        config=config,
        num_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        image_size=args.image_size,
        num_denoise_steps=args.denoise_steps,
    )


if __name__ == "__main__":
    main()
