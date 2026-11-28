"""Controlled training of the Sentinel-1 + Sentinel-2 U-Net (Sen1Floods11 hand labels).

Defaults mirror the selected S1 baseline ``exp2_augmented`` exactly
(15 epochs, batch 2, 256 crops, AdamW lr=1e-3, wd=1e-4, pos_weight=10,
base_channels=32, augmentation on, seed 42, same official train/valid split,
same loss, same valid-pixel mask, best checkpoint chosen on validation Dice).
The test split is never touched here.

Usage:
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/train_multimodal.py \
        --checkpoint-dir agents-devesh/ml/checkpoints/exp3_multimodal_s1s2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from multimodal_dataset import Sen1Floods11MultimodalDataset
from multimodal_unet import MultimodalUNetConfig, build_multimodal_unet, init_from_s1_checkpoint
from s2_preprocessing import DEFAULT_CLOUD_CONFIG, CloudHeuristicConfig
from train import evaluate_split, masked_bce_dice_loss, set_seed
from unet import count_parameters


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sen1Floods11 S1+S2 U-Net")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--checkpoint-dir", default="agents-devesh/ml/checkpoints/exp3_multimodal_s1s2")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pos-weight", type=float, default=10.0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--s2-validity-channel", action=argparse.BooleanOptionalAction, default=True,
                        help="Add the S2 validity mask as a 5th input channel (default on)")
    parser.add_argument("--cloud-mask", action=argparse.BooleanOptionalAction, default=True,
                        help="Treat cloud-suspect pixels as invalid optical data (default on)")
    parser.add_argument("--warm-start-from", default=None,
                        help="Optional S1 checkpoint to initialise from (off for the controlled comparison)")
    parser.add_argument("--max-train-batches", type=int, default=None,
                        help="Smoke-test only: stop each epoch after N batches")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    cloud_config = CloudHeuristicConfig(
        enabled=args.cloud_mask,
        blue_b2_min=DEFAULT_CLOUD_CONFIG.blue_b2_min,
        cirrus_b10_min=DEFAULT_CLOUD_CONFIG.cirrus_b10_min,
    )

    common = dict(include_s2_validity_channel=args.s2_validity_channel,
                  cloud_config=cloud_config, require_s2=True, seed=args.seed)
    train_ds = Sen1Floods11MultimodalDataset(args.data_dir, "train", crop_size=args.crop_size,
                                             augment=args.augment, **common)
    valid_ds = Sen1Floods11MultimodalDataset(args.data_dir, "valid", crop_size=None,
                                             augment=False, **common)
    if len(train_ds) == 0 or len(valid_ds) == 0:
        raise RuntimeError(f"Insufficient chips (train={len(train_ds)}, valid={len(valid_ds)})")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=use_amp)
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False,
                              num_workers=0, pin_memory=use_amp)

    model_config = MultimodalUNetConfig(include_s2_validity_channel=args.s2_validity_channel,
                                        base_channels=args.base_channels)
    model = build_multimodal_unet(model_config)
    warm_start = init_from_s1_checkpoint(model, args.warm_start_from) if args.warm_start_from else None
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0
    history: list[dict] = []
    print(f"Training on {device} (AMP={use_amp}, augment={args.augment}) | "
          f"channels={model_config.channels} | params={count_parameters(model):,} | "
          f"train_chips={len(train_ds)} valid_chips={len(valid_ds)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, steps = 0.0, 0
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = masked_bce_dice_loss(logits, targets, valid_mask, pos_weight=args.pos_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())
            steps += 1
            if args.max_train_batches is not None and steps >= args.max_train_batches:
                break

        val = evaluate_split(model, valid_loader, device=device, pos_weight=args.pos_weight)
        record = {"epoch": epoch, "train_loss": round(train_loss / max(1, steps), 5),
                  **{f"val_{k}": round(val[k], 5) for k in ("loss", "iou", "dice", "precision", "recall")}}
        history.append(record)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={record['train_loss']:.4f} | "
              f"val_loss={record['val_loss']:.4f} | IoU={record['val_iou']:.4f} | "
              f"Dice={record['val_dice']:.4f} | P={record['val_precision']:.4f} | "
              f"R={record['val_recall']:.4f}")

        if val["dice"] > best_dice:
            best_dice = val["dice"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "base_channels": args.base_channels,
                "model_config": model_config.to_dict(),
                "cloud_config": vars(cloud_config),
                "warm_start": warm_start,
                "val_metrics": val,
                "args": vars(args),
            }, ckpt_dir / "unet_best.pt")

    (ckpt_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training complete. Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
