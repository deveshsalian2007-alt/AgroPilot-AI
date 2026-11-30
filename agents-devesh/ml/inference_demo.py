"""Run the S1 inference module over the validation split: consistency check + error analysis.

1. Runs ``inference.predict_s1`` on every validation chip for the candidate checkpoint
   (Exp 2 seed 7) and the comparison checkpoint (Exp 2 seed 42).
2. Verifies pooled TP/FP/FN/TN equal the counts produced by ``compare_experiments.py``
   (the existing evaluation implementation), if that JSON is present.
3. Characterises errors (candidate model) with deterministic, documented rules:
     boundary      FP/FN within 2 px (5x5 window) of a hand-label water/land edge
     dark FP       non-boundary FP with VV < -18 dB (radar-dark land: smooth soil, sand, shadow)
     bright FN     non-boundary FN with VV > -15 dB (roughened water, flooded vegetation, built-up)
   These dB thresholds are descriptive heuristics, not physical classifications.
4. Picks representative chips by fixed rules and saves VV/VH/probability/mask/GT/error plots.

Validation split only. Outputs: agents-devesh/ml/outputs/inference_demo/
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dataset import load_label_hw, load_split_pairs
from geotiff_io import read_s1_geotiff
from inference import load_s1_model, predict_s1
from inference_viz import compare_with_label, label_valid_mask, plot_prediction
from multimodal_dataset import chip_event_name

DARK_FP_VV_DB = -18.0
BRIGHT_FN_VV_DB = -15.0
BOUNDARY_RADIUS = 2
VV_BINS = np.arange(-50.0, 20.25, 0.25)


def boundary_zone(label: np.ndarray, radius: int = BOUNDARY_RADIUS) -> np.ndarray:
    water = torch.from_numpy((label == 1).astype(np.float32))[None, None]
    land = torch.from_numpy((label == 0).astype(np.float32))[None, None]
    k = 2 * radius + 1
    dil = lambda t: torch.nn.functional.max_pool2d(t, k, stride=1, padding=radius)[0, 0].numpy() > 0
    return dil(water) & dil(land)


def hist_median(hist: np.ndarray) -> float | None:
    total = hist.sum()
    if total == 0:
        return None
    idx = int(np.searchsorted(np.cumsum(hist), total / 2))
    return float((VV_BINS[idx] + VV_BINS[idx + 1]) / 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation inference demo and error analysis")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--candidate", default="agents-devesh/ml/checkpoints/exp2_seed7/unet_best.pt")
    parser.add_argument("--comparison", default="agents-devesh/ml/checkpoints/exp2_augmented/unet_best.pt")
    parser.add_argument("--reference-json", default="agents-devesh/ml/outputs/experiment_comparison_valid_seeds.json")
    parser.add_argument("--reference-names", nargs=2, default=["exp2_s7", "exp2_s42"])
    parser.add_argument("--output-dir", default="agents-devesh/ml/outputs/inference_demo")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    out = Path(args.output_dir)
    (out / "visualizations").mkdir(parents=True, exist_ok=True)
    models = {"candidate": load_s1_model(args.candidate), "comparison": load_s1_model(args.comparison)}
    pairs = load_split_pairs(args.data_dir, "valid")

    pooled = {k: defaultdict(int) for k in models}
    rows, cache = [], {}
    err = defaultdict(int)
    hists = {c: np.zeros(len(VV_BINS) - 1, dtype=np.int64) for c in ("tp", "tn", "fp", "fn")}
    per_event = defaultdict(lambda: defaultdict(int))
    timings = []
    for chip_id, s1_path, label_path in pairs:
        s1, georef, _ = read_s1_geotiff(s1_path)
        label = load_label_hw(label_path)
        row = {"chip_id": chip_id, "event": chip_event_name(chip_id)}
        for key, model in models.items():
            t0 = time.perf_counter()
            pred = predict_s1(model, s1, threshold=args.threshold)
            if key == "candidate":
                timings.append(time.perf_counter() - t0)
            cmp_ = compare_with_label(pred.water_mask, pred.valid_mask, label)
            for k in ("tp", "fp", "fn", "tn"):
                pooled[key][k] += cmp_[k]
            row.update({f"{key}_{k}": cmp_[k] for k in ("iou", "precision", "recall", "tp", "fp", "fn")})
            if key == "candidate":
                cand = pred
        row["evaluated_pixels"] = cmp_["evaluated_pixels"]
        row["label_water_fraction"] = cmp_["label_water_pixels"] / max(1, cmp_["evaluated_pixels"])

        # Error characterisation (candidate)
        valid = label_valid_mask(label, cand.valid_mask)
        truth = label == 1
        fp = cand.water_mask & ~truth & valid
        fn = ~cand.water_mask & truth & valid
        bnd = boundary_zone(label)
        vv = s1[0]
        counts = {"fp_boundary": int((fp & bnd).sum()), "fn_boundary": int((fn & bnd).sum()),
                  "fp_dark": int((fp & ~bnd & (vv < DARK_FP_VV_DB)).sum()),
                  "fn_bright": int((fn & ~bnd & (vv > BRIGHT_FN_VV_DB)).sum())}
        counts["fp_other"] = int(fp.sum()) - counts["fp_boundary"] - counts["fp_dark"]
        counts["fn_other"] = int(fn.sum()) - counts["fn_boundary"] - counts["fn_bright"]
        for k, v in counts.items():
            err[k] += v
            per_event[row["event"]][k] += v
        per_event[row["event"]]["fp"] += int(fp.sum())
        per_event[row["event"]]["fn"] += int(fn.sum())
        per_event[row["event"]]["tp"] += row["candidate_tp"]
        per_event[row["event"]]["chips"] += 1
        row.update(counts)
        masks = {"tp": cand.water_mask & truth & valid, "tn": ~cand.water_mask & ~truth & valid, "fp": fp, "fn": fn}
        for c, m in masks.items():
            hists[c] += np.histogram(np.clip(vv[m], VV_BINS[0], VV_BINS[-1] - 1e-3), bins=VV_BINS)[0]
        rows.append(row)
        cache[chip_id] = (s1_path, label_path)

    # 1. Consistency with the existing evaluation implementation.
    consistency = {"checked": False}
    ref_path = Path(args.reference_json)
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))["pooled"]
        consistency = {"checked": True, "reference": str(ref_path).replace("\\", "/")}
        for key, ref_name in zip(models, args.reference_names):
            exp = {k: ref[ref_name]["all"][k] for k in ("tp", "fp", "fn", "tn")}
            got = dict(pooled[key])
            consistency[key] = {"reference_name": ref_name, "inference_counts": got, "reference_counts": exp,
                                "identical": got == exp}

    def metrics(c: dict) -> dict:
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        return {"iou": tp / (tp + fp + fn), "dice": 2 * tp / (2 * tp + fp + fn),
                "precision": tp / (tp + fp), "recall": tp / (tp + fn), **c}

    # 2. Representative chips (candidate), fixed rules.
    wet = [r for r in rows if r["label_water_fraction"] >= 0.01 and r["candidate_iou"] is not None]
    wet_sorted = sorted(wet, key=lambda r: r["candidate_iou"])
    picks: dict[str, str] = {}
    def add(reason, r):
        picks.setdefault(r["chip_id"], reason)
    add("median IoU (>=1% label water)", wet_sorted[len(wet_sorted) // 2])
    add("best IoU (>=1% label water)", wet_sorted[-1])
    add("worst IoU (>=1% label water)", wet_sorted[0])
    add("most false positives", max(rows, key=lambda r: r["candidate_fp"]))
    add("most false negatives", max(rows, key=lambda r: r["candidate_fn"]))
    dry = [r for r in rows if r["label_water_fraction"] < 0.005]
    if dry:
        add("dry chip with most false positives", max(dry, key=lambda r: r["candidate_fp"]))
    for event in ("India", "Paraguay", "Pakistan", "Somalia"):
        ev = [r for r in rows if r["event"] == event]
        if ev:
            add(f"{event}: chip with most labelled water", max(ev, key=lambda r: r["label_water_fraction"]))

    model = models["candidate"]
    visuals = []
    for chip_id, reason in picks.items():
        s1_path, label_path = cache[chip_id]
        s1, _, _ = read_s1_geotiff(s1_path)
        label = load_label_hw(label_path)
        pred = predict_s1(model, s1, threshold=args.threshold)
        cmp_ = compare_with_label(pred.water_mask, pred.valid_mask, label)
        png = plot_prediction(s1, pred.probability, pred.water_mask, pred.valid_mask,
                              out / "visualizations" / f"{chip_id}.png",
                              title=f"{chip_id} ({chip_event_name(chip_id)}) | Exp 2 seed 7 | {reason}",
                              label=label, metrics=cmp_)
        visuals.append({"chip_id": chip_id, "reason": reason, "png": png,
                        **{k: cmp_[k] for k in ("iou", "precision", "recall", "fp", "fn")}})

    # 3. CPU timing on a few chips (the GPU timing is from the main loop).
    cpu_model = load_s1_model(args.candidate, device="cpu")
    cpu_t = []
    for chip_id, s1_path, _ in pairs[:3]:
        s1, _, _ = read_s1_geotiff(s1_path)
        t0 = time.perf_counter()
        predict_s1(cpu_model, s1, threshold=args.threshold)
        cpu_t.append(time.perf_counter() - t0)

    fp_total = pooled["candidate"]["fp"]
    fn_total = pooled["candidate"]["fn"]
    report = {
        "split": "valid", "chips": len(rows), "threshold": args.threshold,
        "candidate": models["candidate"].describe(), "comparison": models["comparison"].describe(),
        "pooled": {k: metrics(dict(v)) for k, v in pooled.items()},
        "consistency_with_compare_experiments": consistency,
        "error_breakdown_candidate": {
            "rules": {"boundary_radius_px": BOUNDARY_RADIUS, "dark_fp_vv_db_below": DARK_FP_VV_DB,
                      "bright_fn_vv_db_above": BRIGHT_FN_VV_DB},
            "fp_total": fp_total, "fn_total": fn_total,
            **{k: {"pixels": v, "share": v / (fp_total if k.startswith("fp") else fn_total)} for k, v in err.items()},
            "vv_median_db_histogram_binned": {c: hist_median(h) for c, h in hists.items()},
        },
        "per_event_candidate": {e: {**dict(v), "iou": v["tp"] / max(1, v["tp"] + v["fp"] + v["fn"]),
                                    "fp_share_of_all_fp": v["fp"] / fp_total, "fn_share_of_all_fn": v["fn"] / fn_total}
                                for e, v in sorted(per_event.items())},
        "representative_chips": visuals,
        "timing_seconds_per_512_chip": {"device": str(models["candidate"].device),
                                        "mean": float(np.mean(timings[1:])) if len(timings) > 1 else None,
                                        "cpu_mean_3_chips": float(np.mean(cpu_t))},
    }
    (out / "error_analysis_valid.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out / "per_chip_valid.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for k, v in report["pooled"].items():
        print(f"{k}: IoU={v['iou']:.4f} Dice={v['dice']:.4f} P={v['precision']:.4f} R={v['recall']:.4f} "
              f"FP={v['fp']} FN={v['fn']}")
    print("consistency:", {k: v.get("identical") for k, v in consistency.items() if isinstance(v, dict)})
    print(json.dumps(report["error_breakdown_candidate"], indent=1))
    for e, v in report["per_event_candidate"].items():
        print(f"{e:10s} chips={v['chips']:2d} IoU={v['iou']:.3f} FP={v['fp']:>8d} ({100*v['fp_share_of_all_fp']:.1f}%) "
              f"FN={v['fn']:>7d} ({100*v['fn_share_of_all_fn']:.1f}%)")
    for v in visuals:
        print(v)
    print("timing:", report["timing_seconds_per_512_chip"])


if __name__ == "__main__":
    main()
