"""CLI: Sentinel-1 water-segmentation inference on a Sen1Floods11-format GeoTIFF.

Produces, in ``--output-dir``:
    probability.tif    float32 water probability, NaN = nodata (GeoTIFF if source georeferenced)
    water_mask.tif     uint8: 1 water, 0 not water, 255 nodata (GeoTIFF if source georeferenced)
    prediction.png     VV / VH / probability / mask (+ ground truth / error map when a label exists)
    summary.json       model, input, threshold, counts, optional label comparison and field stats, warnings

Examples (run from repository root):
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/infer_s1.py --chip-id Ghana_5079
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/infer_s1.py --s1-path some_S1.tif --no-label

Test-split chips are refused unless ``--allow-test-split`` is passed (the test split is
reserved for a single final evaluation).
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dataset import SPLIT_FILENAMES, load_label_hw
from field_stats import field_water_statistics
from geotiff_io import read_georeference, read_s1_geotiff, write_raster
from inference import DEFAULT_CHECKPOINT, load_s1_model, predict_s1, preprocessing_spec
from inference_viz import compare_with_label, plot_field_overlay, plot_prediction
from multimodal_dataset import chip_event_name, load_event_metadata


def find_chip_split(data_dir: Path, chip_id: str) -> str | None:
    for split, name in SPLIT_FILENAMES.items():
        path = data_dir / "splits" / name
        if path.exists():
            with path.open(encoding="utf-8", newline="") as fh:
                if any(row and row[0] == f"{chip_id}_S1Hand.tif" for row in csv.reader(fh)):
                    return split
    return None


def run(args: argparse.Namespace) -> dict:
    data_dir = Path(args.data_dir)
    chip_id, split, label_path = args.chip_id, None, None
    if args.chip_id:
        s1_path = data_dir / "S1Hand" / f"{chip_id}_S1Hand.tif"
        split = find_chip_split(data_dir, chip_id)
        if split == "test" and not args.allow_test_split:
            raise SystemExit(f"{chip_id} is in the held-out test split; refusing (use --allow-test-split "
                             "only for the single final evaluation).")
        if not args.no_label:
            label_path = data_dir / "LabelHand" / f"{chip_id}_LabelHand.tif"
    else:
        s1_path = Path(args.s1_path)
        chip_id = s1_path.stem.replace("_S1Hand", "")
        if args.label_path:
            label_path = Path(args.label_path)
    if not s1_path.exists():
        raise SystemExit(f"S1 input not found: {s1_path}")

    model = load_s1_model(args.checkpoint, device=args.device)
    s1, georef, warnings = read_s1_geotiff(s1_path)
    pred = predict_s1(model, s1, threshold=args.threshold, tile_size=args.tile_size)
    warnings += pred.warnings

    out_dir = Path(args.output_dir or f"agents-devesh/ml/outputs/inference/{chip_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    geo_p = write_raster(out_dir / "probability.tif", pred.probability, georef, nodata=float("nan"),
                         description="water_probability")
    geo_m = write_raster(out_dir / "water_mask.tif", pred.mask_uint8(), georef, nodata=255,
                         description="water_mask_1water_0notwater_255nodata")

    label_cmp = label = None
    if label_path is not None and label_path.exists():
        label = load_label_hw(label_path)
        label_grid = read_georeference(label_path)
        if label.shape != pred.water_mask.shape:
            raise SystemExit(f"Label shape {label.shape} != input shape {pred.water_mask.shape}")
        if georef is not None and label_grid is not None and not georef.aligned_with(label_grid):
            warnings.append("Label grid transform differs from S1 grid; label comparison skipped.")
            label = None
        else:
            label_cmp = compare_with_label(pred.water_mask, pred.valid_mask, label)
            label_cmp["label_path"] = str(label_path).replace("\\", "/")
            label_cmp["note"] = ("Reference comparison against the Sen1Floods11 hand label for this chip "
                                 f"({split or 'unknown'} split); not available for operational imagery.")

    png = plot_prediction(s1, pred.probability, pred.water_mask, pred.valid_mask, out_dir / "prediction.png",
                          title=f"{chip_id} | {model.name} | threshold {args.threshold}",
                          label=label, metrics=label_cmp)

    field = field_png = None
    if args.field_geojson:
        if georef is None:
            warnings.append("Field statistics skipped: input has no georeferencing.")
        else:
            gj = json.loads(Path(args.field_geojson).read_text(encoding="utf-8"))
            features = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
            field = []
            for i, feat in enumerate(features):
                stats = field_water_statistics(pred.water_mask, pred.valid_mask, feat, georef,
                                               polygon_crs=args.field_crs)
                props = feat.get("properties") or {}
                field.append({"feature_index": i, "feature_id": feat.get("id") or props.get("name"),
                              "properties": props, **stats})
            field_png = plot_field_overlay(pred.water_mask, pred.valid_mask, gj, georef.transform, field,
                                           out_dir / "field_overlay.png",
                                           title=f"{chip_id} | predicted surface water and field polygons")

    event = chip_event_name(chip_id)
    meta = load_event_metadata(data_dir).get(event, {}) if args.chip_id else {}
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {**model.describe(), "preprocessing": preprocessing_spec()},
        "input": {"chip_id": chip_id, "split": split, "s1_path": str(s1_path).replace("\\", "/"),
                  "source": "Sen1Floods11 v1.1 HandLabeled S1Hand (GEE Sentinel-1 GRD, sigma0 dB)"
                  if args.chip_id else "user-supplied GeoTIFF",
                  "event": event if args.chip_id else None,
                  "s1_acquisition_date": meta.get("s1_date"),
                  "acquisition_date_note": "event-level date from Sen1Floods11_Metadata.geojson" if meta else
                  "acquisition date not available from the input file",
                  "georeference": georef.to_dict() if georef else None},
        "threshold": args.threshold,
        "prediction": pred.summary(),
        "outputs": {"probability": str(out_dir / "probability.tif").replace("\\", "/"),
                    "water_mask": str(out_dir / "water_mask.tif").replace("\\", "/"),
                    "georeferenced": bool(geo_p and geo_m), "visualization": png,
                    "field_overlay": field_png},
        "label_comparison": label_cmp,
        "field_geojson": str(args.field_geojson).replace("\\", "/") if args.field_geojson else None,
        "field_statistics": field,
        "warnings": warnings,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="S1 (VV+VH) water-segmentation inference")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--chip-id", help="Sen1Floods11 chip id, e.g. Ghana_5079 (resolved under --data-dir)")
    src.add_argument("--s1-path", help="Path to a 2-band VV/VH dB GeoTIFF in Sen1Floods11 S1Hand format")
    parser.add_argument("--label-path", help="Optional LabelHand-format label for --s1-path")
    parser.add_argument("--no-label", action="store_true", help="Do not compare with the hand label")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--field-geojson", help="Optional GeoJSON Polygon/Feature file for field statistics")
    parser.add_argument("--field-crs", default="EPSG:4326")
    parser.add_argument("--output-dir")
    parser.add_argument("--allow-test-split", action="store_true")
    args = parser.parse_args()
    summary = run(args)
    p = summary["prediction"]
    print(f"{summary['input']['chip_id']}: valid={p['valid_pixels']} water={p['water_pixels']} "
          f"({(p['water_fraction_of_valid'] or 0) * 100:.2f}% of valid) georeferenced="
          f"{summary['outputs']['georeferenced']}")
    if summary["label_comparison"]:
        c = summary["label_comparison"]
        fmt = lambda v: "n/a" if v is None else f"{v:.4f}"
        print(f"  vs hand label: IoU={fmt(c['iou'])} Dice={fmt(c['dice'])} P={fmt(c['precision'])} "
              f"R={fmt(c['recall'])} TP={c['tp']} FP={c['fp']} FN={c['fn']}")
    for f in summary["field_statistics"] or []:
        print(f"  field {f['feature_id']}: area={f['field_area_ha']:.4f} ha water={f['predicted_water_area_ha']:.4f} ha "
              f"({f['water_percent_of_field']:.2f}% of field; pixels={f['pixels_touched']})")
        for w in f["warnings"]:
            print(f"    field warning: {w}")
    for w in summary["warnings"]:
        print(f"  WARNING: {w}")
    print(f"Saved {summary['outputs']['visualization'].rsplit('/', 1)[0]}/summary.json")


if __name__ == "__main__":
    main()
