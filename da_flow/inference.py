"""Inference script for DA-Flow.

Estimates optical flow between two input images using a trained DA-Flow model.
Supports visualization of flow fields using the standard color wheel encoding.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from da_flow.config import DAFlowConfig
from da_flow.model.da_flow import DAFlow


def load_model(
    checkpoint_path: str | None = None,
    config: DAFlowConfig | None = None,
    device: str = "cpu",
) -> DAFlow:
    """Load a DA-Flow model from checkpoint or create with default weights.

    Args:
        checkpoint_path: Path to .pt checkpoint file (optional)
        config: Model config (used if no checkpoint)
        device: Device string

    Returns:
        Loaded model in eval mode
    """
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", config or DAFlowConfig())
        model = DAFlow(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = DAFlow(config or DAFlowConfig())

    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def estimate_flow(
    model: DAFlow,
    image1: torch.Tensor,
    image2: torch.Tensor,
    iters: int | None = None,
) -> torch.Tensor:
    """Estimate optical flow from image1 to image2.

    Args:
        model: DA-Flow model
        image1: (1, 3, H, W) or (3, H, W) source image in [0, 1]
        image2: Same shape as image1, target image
        iters: Override number of refinement iterations

    Returns:
        (1, 2, H, W) optical flow field
    """
    if image1.ndim == 3:
        image1 = image1.unsqueeze(0)
        image2 = image2.unsqueeze(0)

    # Pad to multiple of 64 for clean downsampling
    _, _, H, W = image1.shape
    pad_h = (64 - H % 64) % 64
    pad_w = (64 - W % 64) % 64
    if pad_h > 0 or pad_w > 0:
        image1 = torch.nn.functional.pad(image1, (0, pad_w, 0, pad_h), mode="reflect")
        image2 = torch.nn.functional.pad(image2, (0, pad_w, 0, pad_h), mode="reflect")

    flow_preds = model(image1, image2, iters=iters)
    flow = flow_preds[-1]  # Final iteration

    # Remove padding
    if pad_h > 0 or pad_w > 0:
        flow = flow[:, :, :H, :W]

    return flow


def flow_to_color(flow: np.ndarray, max_flow: float | None = None) -> np.ndarray:
    """Convert optical flow to color visualization using HSV encoding.

    Args:
        flow: (H, W, 2) optical flow
        max_flow: Maximum flow magnitude for normalization

    Returns:
        (H, W, 3) uint8 RGB visualization
    """
    u = flow[:, :, 0]
    v = flow[:, :, 1]

    magnitude = np.sqrt(u**2 + v**2)
    angle = np.arctan2(v, u)

    if max_flow is None:
        max_flow = max(magnitude.max(), 1e-5)

    # HSV encoding: hue = direction, saturation = 1, value = magnitude
    h = (angle + np.pi) / (2 * np.pi)
    s = np.ones_like(h)
    v_channel = np.clip(magnitude / max_flow, 0, 1)

    # HSV to RGB
    hsv = np.stack([h, s, v_channel], axis=-1)
    rgb = _hsv_to_rgb(hsv)
    return (rgb * 255).astype(np.uint8)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Convert HSV to RGB (vectorized)."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = (h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)

    rgb = np.zeros_like(hsv)
    for idx, (r, g, b) in enumerate(
        [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    ):
        mask = i == idx
        rgb[mask, 0] = r[mask]
        rgb[mask, 1] = g[mask]
        rgb[mask, 2] = b[mask]
    return rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="DA-Flow Inference")
    parser.add_argument("--image1", type=str, required=True, help="Path to source image")
    parser.add_argument("--image2", type=str, required=True, help="Path to target image")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint")
    parser.add_argument("--output", type=str, default="flow_output.npy", help="Output path")
    parser.add_argument("--vis-output", type=str, default=None, help="Visualization output path")
    parser.add_argument("--iters", type=int, default=None, help="Refinement iterations")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    # Load images
    try:
        import torchvision.transforms as T
        from PIL import Image

        transform = T.Compose([T.ToTensor()])
        img1 = transform(Image.open(args.image1).convert("RGB"))
        img2 = transform(Image.open(args.image2).convert("RGB"))
    except ImportError:
        print("PIL/torchvision not available. Using random test images.")
        img1 = torch.rand(3, 256, 256)
        img2 = torch.rand(3, 256, 256)

    model = load_model(args.checkpoint, device=args.device)
    img1 = img1.to(args.device)
    img2 = img2.to(args.device)

    flow = estimate_flow(model, img1, img2, iters=args.iters)

    # Save flow
    flow_np = flow.squeeze(0).permute(1, 2, 0).cpu().numpy()
    np.save(args.output, flow_np)
    print(f"Flow saved to {args.output} (shape: {flow_np.shape})")

    # Save visualization
    if args.vis_output:
        vis = flow_to_color(flow_np)
        Image.fromarray(vis).save(args.vis_output)
        print(f"Visualization saved to {args.vis_output}")


if __name__ == "__main__":
    main()
