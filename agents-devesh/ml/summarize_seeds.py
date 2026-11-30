"""Summarise a multi-seed comparison produced by compare_experiments.py.

Model names in the comparison JSON must follow ``<experiment>_s<seed>`` (e.g.
``exp3_s42``). For every experiment this prints per-seed and mean pooled metrics
per region, best epoch / val loss from each run's training_history.json, the
epoch-to-epoch spread of validation Dice, and same-seed chip-level win counts.

Usage:
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/summarize_seeds.py \
        --comparison agents-devesh/ml/outputs/experiment_comparison_valid_seeds.json \
        --checkpoint-dirs exp2_s42=agents-devesh/ml/checkpoints/exp2_augmented ...
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

REGIONS = ("all", "s2_clear", "s2_cloudy")
METRICS = ("iou", "dice", "precision", "recall", "fp", "fn")


def split_name(name: str) -> tuple[str, int]:
    exp, seed = name.rsplit("_s", 1)
    return exp, int(seed)


def history_stats(ckpt_dir: Path) -> dict:
    hist = json.loads((ckpt_dir / "training_history.json").read_text(encoding="utf-8"))
    best = max(hist, key=lambda h: h["val_dice"])  # same rule as the training scripts (first max)
    dices = [h["val_dice"] for h in hist]
    return {"best_epoch": best["epoch"], "best_val_loss": best["val_loss"],
            "best_train_loss": best["train_loss"], "epochs": len(hist),
            "epoch_mean_dice": statistics.mean(dices), "epoch_sd_dice": statistics.stdev(dices)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-seed and mean summary of a comparison JSON")
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--checkpoint-dirs", nargs="+", required=True, help="name=dir pairs")
    parser.add_argument("--min-region-pixels", type=int, default=1000)
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    rep = json.loads(Path(args.comparison).read_text(encoding="utf-8"))
    dirs = dict(item.split("=", 1) for item in args.checkpoint_dirs)
    by_exp: dict[str, dict[int, str]] = defaultdict(dict)
    for name in rep["pooled"]:
        exp, seed = split_name(name)
        by_exp[exp][seed] = name

    summary: dict = {"split": rep["split"], "threshold": rep["threshold"], "experiments": {}}
    for exp, seeds in sorted(by_exp.items()):
        entry = {"runs": {}, "mean": {}}
        for seed, name in sorted(seeds.items()):
            run = {r: {k: rep["pooled"][name][r][k] for k in METRICS + ("pixels",)} for r in REGIONS}
            run["history"] = history_stats(Path(dirs[name]))
            entry["runs"][seed] = run
        for r in REGIONS:
            entry["mean"][r] = {k: statistics.mean(entry["runs"][s][r][k] for s in seeds) for k in METRICS}
        summary["experiments"][exp] = entry

    # Same-seed chip-level wins (exp A seed s vs exp B seed s) per region.
    exps = sorted(by_exp)
    common_seeds = sorted(set.intersection(*(set(by_exp[e]) for e in exps)))
    wins: dict = {}
    for r in REGIONS:
        for i, a in enumerate(exps):
            for b in exps[i + 1:]:
                for s in common_seeds:
                    na, nb = by_exp[a][s], by_exp[b][s]
                    rows = [row for row in rep["per_chip"] if row[f"{r}_pixels"] >= args.min_region_pixels
                            and row[f"{na}_{r}_iou"] is not None and row[f"{nb}_{r}_iou"] is not None]
                    w = sum(row[f"{na}_{r}_iou"] > row[f"{nb}_{r}_iou"] + 1e-9 for row in rows)
                    l = sum(row[f"{nb}_{r}_iou"] > row[f"{na}_{r}_iou"] + 1e-9 for row in rows)
                    wins[f"{r}:{a}_vs_{b}:s{s}"] = {"chips": len(rows), "wins": w, "losses": l}
    summary["same_seed_chip_wins"] = wins

    for exp, entry in summary["experiments"].items():
        for seed, run in entry["runs"].items():
            h = run["history"]
            print(f"{exp} s{seed}: best_epoch={h['best_epoch']} val_loss={h['best_val_loss']:.4f} "
                  f"epoch_mean_dice={h['epoch_mean_dice']:.4f} sd={h['epoch_sd_dice']:.4f}")
        for r in REGIONS:
            for label, vals in [*((f"s{s}", entry["runs"][s][r]) for s in entry["runs"]), ("mean", entry["mean"][r])]:
                print(f"  {r:9s} {label:5s} IoU={vals['iou']:.4f} Dice={vals['dice']:.4f} "
                      f"P={vals['precision']:.4f} R={vals['recall']:.4f} FP={vals['fp']:.0f} FN={vals['fn']:.0f}")
    for k, v in wins.items():
        print(f"{k}: {v['wins']}/{v['losses']} of {v['chips']} chips")
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
