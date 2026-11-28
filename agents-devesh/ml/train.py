"""Training script for Sentinel-1 U-Net binary water segmentation.

Designed for 6 GB VRAM (RTX 4050 Laptop GPU) using:
- Masked BCEWithLogitsLoss (with pos_weight for class imbalance) + Masked Soft Dice Loss
- Automatic Mixed Precision (AMP) on CUDA
- Strict masking of ``-1`` (nodata) pixels
- Official train/valid split manifests (no split leakage)

Usage:
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/train.py --epochs 10
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import Sen1Floods11Dataset
from unet import UNet, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_bce_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: float = 10.0,
    bce_weight: float = 0.5,
) -> torch.Tensor:
    """Compute masked BCEWithLogits + Soft Dice loss over valid pixels only."""
    mask = valid_mask.float()
    valid_count = mask.sum()
    if valid_count.item() == 0:
        return logits.sum() * 0.0

    weight = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
    bce_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=weight)
    bce_map = bce_fn(logits, targets) * mask
    bce_loss = bce_map.sum() / valid_count

    probs = torch.sigmoid(logits) * mask
    masked_targets = targets * mask
    intersection = (probs * masked_targets).sum()
    union = probs.sum() + masked_targets.sum()
    dice_loss = 1.0 - (2.0 * intersection + 1e-6) / (union + 1e-6)

    return bce_weight * bce_loss + (1.0 - bce_weight) * dice_loss


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: float,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Evaluate loss, IoU, Dice, Precision, and Recall on valid pixels."""
    model.eval()
    total_loss = 0.0
    batches = 0
    tp = fp = fn = tn = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)

        logits = model(images)
        loss = masked_bce_dice_loss(logits, targets, valid_mask, pos_weight=pos_weight)
        total_loss += float(loss.item())
        batches += 1

        preds = (torch.sigmoid(logits) >= threshold) & valid_mask
        trues = (targets >= 0.5) & valid_mask

        tp += int((preds & trues).sum().item())
        fp += int((preds & ~trues & valid_mask).sum().item())
        fn += int((~preds & trues).sum().item())
        tn += int((~preds & ~trues & valid_mask).sum().item())

    iou = tp / max(1, tp + fp + fn)
    dice = (2 * tp) / max(1, 2 * tp + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "loss": total_loss / max(1, batches),
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sen1Floods11 U-Net")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--checkpoint-dir", default="agents-devesh/ml/checkpoints")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pos-weight", type=float, default=10.0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable random flip & 90-deg rotation augmentations during training",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_ds = Sen1Floods11Dataset(
        args.data_dir, "train", crop_size=args.crop_size, augment=args.augment, seed=args.seed
    )
    valid_ds = Sen1Floods11Dataset(
        args.data_dir, "valid", crop_size=None, augment=False, seed=args.seed
    )

    if len(train_ds) == 0 or len(valid_ds) == 0:
        raise RuntimeError(
            f"Insufficient valid chips (train={len(train_ds)}, valid={len(valid_ds)}). "
            "Download dataset pairs first."
        )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=use_amp
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=use_amp
    )

    model = UNet(in_channels=2, base_channels=args.base_channels, num_levels=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0
    history: list[dict] = []

    print(
        f"Training on {device} (AMP={use_amp}, augment={args.augment}) | "
        f"params={count_parameters(model):,} | "
        f"train_chips={len(train_ds)} valid_chips={len(valid_ds)}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        steps = 0

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = masked_bce_dice_loss(
                    logits, targets, valid_mask, pos_weight=args.pos_weight
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += float(loss.item())
            steps += 1

        avg_train_loss = train_loss / max(1, steps)
        val_metrics = evaluate_split(
            model, valid_loader, device=device, pos_weight=args.pos_weight
        )
        record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_iou": round(val_metrics["iou"], 5),
            "val_dice": round(val_metrics["dice"], 5),
            "val_precision": round(val_metrics["precision"], 5),
            "val_recall": round(val_metrics["recall"], 5),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={record['train_loss']:.4f} | "
            f"val_loss={record['val_loss']:.4f} | IoU={record['val_iou']:.4f} | "
            f"Dice={record['val_dice']:.4f} | P={record['val_precision']:.4f} | "
            f"R={record['val_recall']:.4f}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "base_channels": args.base_channels,
                    "val_metrics": val_metrics,
                    "args": vars(args),
                },
                ckpt_dir / "unet_best.pt",
            )

    (ckpt_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Training complete. Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
