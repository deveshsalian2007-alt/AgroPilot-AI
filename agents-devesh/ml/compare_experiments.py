"""Compare several checkpoints on identical validation pixels, pooled AND per chip/event.

Pixels within a chip are strongly correlated, so pooled pixel metrics alone
overstate certainty. This script additionally reports per-chip IoU, per-event
pooled IoU, and chip-level win counts for each region:

    all         labelled & S1-finite pixels (the training/eval valid_mask)
    s2_clear    subset where S2 Red/NIR is valid and not cloud-suspect
    s2_cloudy   subset where S2 is nodata or cloud-suspect

Checkpoints are auto-detected: S1-only (no ``model_config``) receive image[:, :2];
multimodal checkpoints receive 4 or 5 channels per their stored config.
All models share one dataset pass and the S2 quality mask from the default
cloud configuration (must match each multimodal checkpoint's cloud_config).

Usage:
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/compare_experiments.py --split valid \
        --checkpoints exp2=agents-devesh/ml/checkpoints/exp2_augmented/unet_best.pt \
                      exp3=agents-devesh/ml/checkpoints/exp3_multimodal_s1s2/unet_best.pt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from multimodal_dataset import Sen1Floods11MultimodalDataset, chip_event_name
from multimodal_unet import MultimodalUNetConfig, build_multimodal_unet
from s2_preprocessing import DEFAULT_CLOUD_CONFIG
from unet import UNet

REGIONS = ("all", "s2_clear", "s2_cloudy")


def _metrics(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    return {"pixels": tp + fp + fn + tn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "iou": tp / max(1, tp + fp + fn), "dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}


def load_model(path: str, device: torch.device) -> tuple[torch.nn.Module, int, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "model_config" in ckpt:
        cfg = ckpt["model_config"]
        if ckpt.get("cloud_config") and ckpt["cloud_config"] != vars(DEFAULT_CLOUD_CONFIG):
            raise ValueError(f"{path} used cloud_config {ckpt['cloud_config']}, "
                             f"comparison uses {vars(DEFAULT_CLOUD_CONFIG)}")
        model = build_multimodal_unet(MultimodalUNetConfig(
            include_s2_validity_channel=cfg["include_s2_validity_channel"],
            base_channels=cfg["base_channels"], num_levels=cfg["num_levels"]))
        n_in = len(cfg["channels"])
    else:
        model = UNet(in_channels=2, base_channels=int(ckpt.get("base_channels", 32)))
        n_in = 2
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), n_in, {"epoch": ckpt.get("epoch"), "inputs": n_in}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pooled + per-chip comparison of checkpoints")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="name=path pairs")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-region-pixels", type=int, default=1000,
                        help="Minimum region pixels for a chip to count in per-chip stats")
    parser.add_argument("--output", default="agents-devesh/ml/outputs/experiment_comparison_valid.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for item in args.checkpoints:
        name, path = item.split("=", 1)
        models[name] = (*load_model(path, device), path)

    # 5-channel stack always; each model slices what it needs.
    ds = Sen1Floods11MultimodalDataset(args.data_dir, args.split, crop_size=None, augment=False,
                                       require_s2=True, include_s2_validity_channel=True,
                                       cloud_config=DEFAULT_CLOUD_CONFIG)
    zero = lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    pooled = {m: {r: zero() for r in REGIONS} for m in models}
    per_event = {m: defaultdict(lambda: {r: zero() for r in REGIONS}) for m in models}
    per_chip: list[dict] = []

    with torch.no_grad():
        for i in range(len(ds)):
            s = ds[i]
            chip = s["chip_id"]
            image = s["image"].unsqueeze(0).to(device)
            valid = s["valid_mask"].to(device)
            s2v = s["s2_valid_mask"].to(device)
            trues = s["target"].to(device) >= 0.5
            regions = {"all": valid, "s2_clear": valid & s2v, "s2_cloudy": valid & ~s2v}
            row = {"chip_id": chip, "event": chip_event_name(chip),
                   **{f"{r}_pixels": int(m.sum()) for r, m in regions.items()}}
            for name, (model, n_in, _, _) in models.items():
                # channel order: VV, VH, Red, NIR, validity -> 2/4/5-input models take a prefix
                preds = torch.sigmoid(model(image[:, :n_in]))[0] >= args.threshold
                for r, region in regions.items():
                    c = {"tp": int((preds & trues & region).sum()), "fp": int((preds & ~trues & region).sum()),
                         "fn": int((~preds & trues & region).sum()), "tn": int((~preds & ~trues & region).sum())}
                    for k in c:
                        pooled[name][r][k] += c[k]
                        per_event[name][row["event"]][r][k] += c[k]
                    row[f"{name}_{r}_iou"] = _metrics(c)["iou"] if (c["tp"] + c["fp"] + c["fn"]) else None
            per_chip.append(row)

    # Chip-level summaries: mean IoU over chips with enough region pixels and some water/pred,
    # and pairwise win counts.
    names = list(models)
    chip_summary = {}
    for r in REGIONS:
        eligible = [row for row in per_chip if row[f"{r}_pixels"] >= args.min_region_pixels
                    and all(row[f"{n}_{r}_iou"] is not None for n in names)]
        entry = {"chips": len(eligible), "events": sorted({row["event"] for row in eligible})}
        for n in names:
            vals = [row[f"{n}_{r}_iou"] for row in eligible]
            entry[f"{n}_mean_chip_iou"] = sum(vals) / len(vals) if vals else None
        for a_i, a in enumerate(names):
            for b in names[a_i + 1:]:
                wins = sum(row[f"{a}_{r}_iou"] > row[f"{b}_{r}_iou"] + 1e-9 for row in eligible)
                losses = sum(row[f"{b}_{r}_iou"] > row[f"{a}_{r}_iou"] + 1e-9 for row in eligible)
                entry[f"{a}_vs_{b}_wins_losses"] = [wins, losses]
        chip_summary[r] = entry

    report = {
        "split": args.split, "chips": len(ds), "threshold": args.threshold,
        "cloud_config": vars(DEFAULT_CLOUD_CONFIG),
        "models": {n: {"path": m[3], **m[2]} for n, m in models.items()},
        "pooled": {n: {r: _metrics(c) for r, c in regs.items()} for n, regs in pooled.items()},
        "per_event": {n: {e: {r: _metrics(c) for r, c in regs.items()} for e, regs in evs.items()}
                      for n, evs in per_event.items()},
        "chip_summary": chip_summary,
        "per_chip": per_chip,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for n in names:
        for r in REGIONS:
            m = report["pooled"][n][r]
            print(f"{n:6s} {r:9s} px={m['pixels']:>9d} IoU={m['iou']:.4f} Dice={m['dice']:.4f} "
                  f"P={m['precision']:.4f} R={m['recall']:.4f} FP={m['fp']} FN={m['fn']}")
    print(json.dumps(chip_summary, indent=1))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
