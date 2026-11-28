"""Compare the S1 baseline and the S1+S2 U-Net on identical pixels.

Metrics (IoU, Dice, Precision, Recall at a fixed threshold) are reported for:
    ``all``            every labelled, S1-finite pixel (same mask as baseline eval)
    ``s2_valid``       subset where Sentinel-2 Red/NIR is a genuine clear observation
    ``s2_invalid``     subset where Sentinel-2 is nodata or cloud-suspect

Channels 0-1 of the multimodal input are produced by the same ``preprocess_s1``
as the baseline, so the S1 model is fed ``image[:, :2]`` from the same sample.

Use ``--split valid`` while developing. Use ``--split test`` once, after the
model and threshold have been fixed on validation.

Usage:
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/evaluate_multimodal.py \
        --split valid --multimodal-checkpoint agents-devesh/ml/checkpoints/exp3_multimodal_s1s2/unet_best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from multimodal_dataset import Sen1Floods11MultimodalDataset
from multimodal_unet import MultimodalUNetConfig, build_multimodal_unet
from s2_preprocessing import CloudHeuristicConfig
from unet import UNet

SUBSETS = ("all", "s2_valid", "s2_invalid")


def _empty() -> dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def _summarise(c: dict[str, int]) -> dict[str, float | int]:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return {**c, "pixels": sum(c.values()),
            "iou": tp / max(1, tp + fp + fn), "dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}


def _accumulate(counts: dict, preds: torch.Tensor, trues: torch.Tensor, region: torch.Tensor) -> None:
    counts["tp"] += int((preds & trues & region).sum())
    counts["fp"] += int((preds & ~trues & region).sum())
    counts["fn"] += int((~preds & trues & region).sum())
    counts["tn"] += int((~preds & ~trues & region).sum())


def load_multimodal(path: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    config = MultimodalUNetConfig(include_s2_validity_channel=cfg["include_s2_validity_channel"],
                                  base_channels=cfg["base_channels"], num_levels=cfg["num_levels"])
    model = build_multimodal_unet(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval(), ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare S1 and S1+S2 U-Nets on identical pixels")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--s1-checkpoint", default="agents-devesh/ml/checkpoints/exp2_augmented/unet_best.pt")
    parser.add_argument("--multimodal-checkpoint", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None, help="JSON output path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mm_model, mm_ckpt = load_multimodal(args.multimodal_checkpoint, device)
    s1_ckpt = torch.load(args.s1_checkpoint, map_location=device, weights_only=False)
    s1_model = UNet(in_channels=2, base_channels=int(s1_ckpt.get("base_channels", 32))).to(device)
    s1_model.load_state_dict(s1_ckpt["model_state_dict"])
    s1_model.eval()

    ds = Sen1Floods11MultimodalDataset(
        args.data_dir, args.split, crop_size=None, augment=False, require_s2=True,
        include_s2_validity_channel=mm_ckpt["model_config"]["include_s2_validity_channel"],
        cloud_config=CloudHeuristicConfig(**mm_ckpt["cloud_config"]),
    )
    counts = {m: {s: _empty() for s in SUBSETS} for m in ("s1_baseline", "s1_s2")}

    with torch.no_grad():
        for i in range(len(ds)):
            sample = ds[i]
            image = sample["image"].unsqueeze(0).to(device)
            valid = sample["valid_mask"].to(device)
            s2_valid = sample["s2_valid_mask"].to(device)
            trues = sample["target"].to(device) >= 0.5
            regions = {"all": valid, "s2_valid": valid & s2_valid, "s2_invalid": valid & ~s2_valid}
            for name, model, inp in (("s1_baseline", s1_model, image[:, :2]), ("s1_s2", mm_model, image)):
                preds = (torch.sigmoid(model(inp))[0] >= args.threshold)
                for subset, region in regions.items():
                    _accumulate(counts[name][subset], preds, trues, region)

    report = {
        "split": args.split, "chips": len(ds), "threshold": args.threshold,
        "s1_checkpoint": args.s1_checkpoint, "multimodal_checkpoint": args.multimodal_checkpoint,
        "multimodal_channels": mm_ckpt["model_config"]["channels"],
        "metrics": {m: {s: _summarise(c) for s, c in subsets.items()} for m, subsets in counts.items()},
    }
    out = Path(args.output or Path(args.multimodal_checkpoint).parent / f"comparison_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({m: {s: {k: round(v, 4) for k, v in d.items() if k in ("iou", "dice", "precision", "recall")}
                          for s, d in subs.items()} for m, subs in report["metrics"].items()}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
