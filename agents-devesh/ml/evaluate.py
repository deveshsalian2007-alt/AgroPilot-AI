"""Evaluation script for trained Sen1Floods11 U-Net checkpoints.

Computes masked IoU, Dice, Precision, and Recall on valid pixels (label != -1)
and saves qualitative prediction previews.

Usage:
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/evaluate.py --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import Sen1Floods11Dataset
from train import evaluate_split
from unet import UNet


@torch.no_grad()
def save_prediction_previews(
    model: UNet,
    dataset: Sen1Floods11Dataset,
    device: torch.device,
    output_dir: Path,
    max_samples: int = 4,
    threshold: float = 0.5,
) -> list[str]:
    """Save VV, VH, ground truth, and predicted water mask side-by-side."""
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    for idx in range(min(max_samples, len(dataset))):
        sample = dataset[idx]
        chip_id = str(sample["chip_id"])
        image = sample["image"].unsqueeze(0).to(device)
        target = sample["target"].squeeze(0).numpy()
        valid = sample["valid_mask"].squeeze(0).numpy()

        prob = torch.sigmoid(model(image)).squeeze().cpu().numpy()
        pred = (prob >= threshold) & valid

        gt_vis = np.zeros((*target.shape, 3), dtype=np.uint8)
        gt_vis[~valid] = [128, 128, 128]
        gt_vis[valid & (target < 0.5)] = [0, 100, 0]
        gt_vis[valid & (target >= 0.5)] = [0, 0, 255]

        pred_vis = np.zeros((*target.shape, 3), dtype=np.uint8)
        pred_vis[~valid] = [128, 128, 128]
        pred_vis[valid & ~pred] = [0, 100, 0]
        pred_vis[valid & pred] = [0, 0, 255]

        fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
        axes[0].imshow(sample["image"][0].numpy(), cmap="gray")
        axes[0].set_title(f"VV (norm) - {chip_id}")
        axes[1].imshow(sample["image"][1].numpy(), cmap="gray")
        axes[1].set_title(f"VH (norm) - {chip_id}")
        axes[2].imshow(gt_vis)
        axes[2].set_title("Ground Truth")
        axes[3].imshow(pred_vis)
        axes[3].set_title("Prediction")
        for ax in axes:
            ax.axis("off")

        out_path = output_dir / f"{chip_id}_eval.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=100, bbox_inches="tight")
        plt.close()
        saved.append(str(out_path))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Sen1Floods11 U-Net checkpoint")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--checkpoint", default="agents-devesh/ml/checkpoints/unet_best.pt")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--output-dir", default="agents-devesh/ml/checkpoints/eval")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    base_channels = int(ckpt.get("base_channels", 32))

    model = UNet(in_channels=2, base_channels=base_channels, num_levels=4).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    ds = Sen1Floods11Dataset(args.data_dir, args.split, crop_size=None, augment=False)
    if len(ds) == 0:
        raise RuntimeError(f"No valid chips found for split '{args.split}'")

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    metrics = evaluate_split(model, loader, device=device, pos_weight=10.0, threshold=args.threshold)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    previews = save_prediction_previews(model, ds, device, out_dir, threshold=args.threshold)

    report = {
        "split": args.split,
        "chips_evaluated": len(ds),
        "threshold": args.threshold,
        "metrics": metrics,
        "previews": previews,
    }
    (out_dir / f"metrics_{args.split}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
