"""Real-data audit of Sen1Floods11 S1/S2/label pairing for the official splits.

For every manifest chip this checks:
    - S2Hand exists, is (13, H, W) int16 with the expected L1C band order
    - S1, S2 and LabelHand share an identical grid (shape, EPSG, pixel size, origin)
    - the chip's footprint lies inside its official event polygon (verifies the
      chip-prefix -> event mapping, e.g. Mekong -> Cambodia) and records the
      official S1/S2 acquisition dates
    - fractions of label nodata, S2 Red/NIR nodata, cloud-suspect pixels, and
      usable optical pixels within labelled pixels
    - NDVI finite range (must lie in [-1, 1])

``--stats`` also computes Red/NIR TOA-reflectance mean/std over valid,
non-cloud-suspect pixels of the TRAIN split only (normalisation constants).

Outputs (default ``agents-devesh/ml/outputs/s2_audit/``):
    paired_manifest.csv   per-chip provenance and quality
    audit_summary.json    aggregate results

Usage:
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/validate_s2_pipeline.py --stats
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dataset import load_label_hw, load_split_pairs
from multimodal_dataset import chip_event_name, load_event_metadata
from s2_preprocessing import (
    DEFAULT_CLOUD_CONFIG,
    S2_BAND_INDEX,
    S2_BAND_NAMES,
    compute_s2_quality_masks,
    dn_to_reflectance,
    grid_bbox,
    grids_aligned,
    load_s2_chw,
    preprocess_s2_red_nir,
    read_band_descriptions,
    read_geotiff_grid,
)


def _polygon_bbox(geometry: dict) -> tuple[float, float, float, float]:
    coords = np.array([pt for ring in geometry["coordinates"] for pt in ring])
    return coords[:, 0].min(), coords[:, 1].min(), coords[:, 0].max(), coords[:, 1].max()


def _inside(inner, outer, tol=1e-6) -> bool:
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol and
            inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Sen1Floods11 S1/S2 pairing")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--output-dir", default="agents-devesh/ml/outputs/s2_audit")
    parser.add_argument("--stats", action="store_true", help="Compute train-only Red/NIR stats")
    args = parser.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = load_event_metadata(data_dir)
    if not events:
        raise FileNotFoundError("Event metadata missing; run download_dataset.py --metadata")

    rows: list[dict] = []
    problems: list[str] = []
    # Cloud-heuristic calibration: B2/B10 distribution on labelled vs label-nodata pixels
    calib = {k: defaultdict(list) for k in ("label_valid", "label_nodata")}
    # Running sums for train Red/NIR stats (float64 for precision)
    sums = np.zeros(2); sq = np.zeros(2); n_stat = 0
    ndvi_min, ndvi_max = np.inf, -np.inf

    for split in ("train", "valid", "test"):
        for chip_id, s1_path, label_path in load_split_pairs(data_dir, split, skip_all_nodata=False):
            s2_path = data_dir / "S2Hand" / f"{chip_id}_S2Hand.tif"
            event_name = chip_event_name(chip_id)
            event = events.get(event_name)
            row = {"chip_id": chip_id, "split": split, "event": event_name,
                   "s1_date": event and event["s1_date"], "s2_date": event and event["s2_date"],
                   "s2_minus_s1_days": event and event["s2_minus_s1_days"],
                   "s2_present": s2_path.exists()}
            if event is None:
                problems.append(f"{chip_id}: no event metadata for '{event_name}'")
            if not s2_path.exists():
                problems.append(f"{chip_id}: S2Hand missing")
                rows.append(row)
                continue

            g1, g2, gl = (read_geotiff_grid(p) for p in (s1_path, s2_path, label_path))
            row["grid_aligned"] = grids_aligned(g1, g2) and grids_aligned(g1, gl)
            if not row["grid_aligned"]:
                problems.append(f"{chip_id}: grid mismatch S1={g1} S2={g2} label={gl}")
            row["inside_event_polygon_bbox"] = bool(event) and _inside(grid_bbox(g1), _polygon_bbox(event["geometry"]))
            if event and not row["inside_event_polygon_bbox"]:
                problems.append(f"{chip_id}: footprint outside {event_name} event bbox")

            names = read_band_descriptions(s2_path)
            dn = load_s2_chw(s2_path)
            row["s2_dtype"] = str(dn.dtype)
            row["s2_band_order_ok"] = names is None or tuple(names) == S2_BAND_NAMES
            label = load_label_hw(label_path)
            labelled = (label == 0) | (label == 1)
            res = preprocess_s2_red_nir(dn)
            total = label.size
            row.update({
                "label_valid_frac": round(labelled.sum() / total, 5),
                "s2_red_nir_nodata_frac": round(res.nodata.sum() / total, 5),
                "s2_cloud_suspect_frac": round(res.cloud_suspect.sum() / total, 5),
                "s2_valid_frac": round(res.valid_mask.sum() / total, 5),
                "s2_valid_within_labelled_frac": round((res.valid_mask & labelled).sum() / max(1, labelled.sum()), 5),
                "cloud_suspect_label_nodata_frac": round((res.cloud_suspect & ~labelled).sum() / max(1, res.cloud_suspect.sum()), 5),
            })
            finite = res.ndvi[np.isfinite(res.ndvi)]
            if finite.size:
                row["ndvi_min"], row["ndvi_mean"], row["ndvi_max"] = (
                    round(float(finite.min()), 4), round(float(finite.mean()), 4), round(float(finite.max()), 4))
                ndvi_min, ndvi_max = min(ndvi_min, finite.min()), max(ndvi_max, finite.max())

            blue = dn_to_reflectance(dn[S2_BAND_INDEX["B2"]])
            cirrus = dn_to_reflectance(dn[S2_BAND_INDEX["B10"]])
            for key, region in (("label_valid", labelled), ("label_nodata", ~labelled)):
                sel = region & np.isfinite(blue)
                if sel.any():
                    # every 16th pixel keeps memory small; percentiles only
                    calib[key]["B2"].append(blue[sel][::16]); calib[key]["B10"].append(cirrus[sel][::16])

            if args.stats and split == "train":
                v = res.valid_mask
                for c, band in enumerate((res.red_reflectance, res.nir_reflectance)):
                    vals = np.clip(band[v].astype(np.float64), 0.0, 1.0)
                    sums[c] += vals.sum(); sq[c] += (vals ** 2).sum()
                n_stat += int(v.sum())
            rows.append(row)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out_dir / "paired_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

    def pct(key, band):
        arr = np.concatenate(calib[key][band]) if calib[key][band] else np.array([np.nan])
        return {p: round(float(np.nanpercentile(arr, p)), 4) for p in (50, 90, 95, 99)}

    by_split = defaultdict(lambda: defaultdict(int))
    for r in rows:
        s = by_split[r["split"]]
        s["chips"] += 1
        s["s2_present"] += int(r["s2_present"])
        s["grid_aligned"] += int(bool(r.get("grid_aligned")))
        s["label_has_valid_pixels"] += int(r.get("label_valid_frac", 0) > 0)
        s["paired_with_any_valid_s2_on_labelled"] += int(r.get("s2_valid_within_labelled_frac", 0) > 0)
        s["paired_with_ge50pct_valid_s2_on_labelled"] += int(r.get("s2_valid_within_labelled_frac", 0) >= 0.5)

    per_event = defaultdict(lambda: {"chips": 0, "s2_valid_within_labelled_mean": 0.0, "cloud_suspect_mean": 0.0})
    for r in rows:
        if "s2_valid_frac" not in r:
            continue
        e = per_event[r["event"]]
        e["chips"] += 1
        e["s2_valid_within_labelled_mean"] += r["s2_valid_within_labelled_frac"]
        e["cloud_suspect_mean"] += r["s2_cloud_suspect_frac"]
        e["s1_date"], e["s2_date"], e["s2_minus_s1_days"] = r["s1_date"], r["s2_date"], r["s2_minus_s1_days"]
    for e in per_event.values():
        e["s2_valid_within_labelled_mean"] = round(e["s2_valid_within_labelled_mean"] / e["chips"], 4)
        e["cloud_suspect_mean"] = round(e["cloud_suspect_mean"] / e["chips"], 4)

    summary = {
        "cloud_heuristic": vars(DEFAULT_CLOUD_CONFIG),
        "by_split": {k: dict(v) for k, v in by_split.items()},
        "per_event": dict(per_event),
        "ndvi_global_range": [float(ndvi_min), float(ndvi_max)],
        "ndvi_within_minus1_1": bool(ndvi_min >= -1 and ndvi_max <= 1),
        "cloud_calibration_toa_percentiles": {k: {b: pct(k, b) for b in ("B2", "B10")} for k in calib},
        "problems": problems,
    }
    if args.stats and n_stat:
        mean = sums / n_stat
        std = np.sqrt(sq / n_stat - mean ** 2)
        summary["train_red_nir_stats"] = {"pixels": n_stat, "mean": mean.round(4).tolist(), "std": std.round(4).tolist()}
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
