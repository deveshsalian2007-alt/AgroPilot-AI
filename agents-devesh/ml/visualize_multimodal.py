"""Six-panel previews of REAL paired Sen1Floods11 chips (no synthetic imagery).

Panels: S1 VV (dB) | S1 VH (dB) | S2 B4 Red (TOA refl.) | S2 B8 NIR (TOA refl.)
        | NDVI (TOA) | hand-labelled water mask.

Invalid optical pixels (nodata or cloud-suspect) are drawn with a hatched
neutral fill and are NOT given a value. NDVI uses a diverging brown-grey-green
scale centred on 0. Label nodata (-1) is drawn hatched.

Usage:
    agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/visualize_multimodal.py \
        --split valid --chips Ghana_24858 India_1068117
    # no --chips: one chip per event (highest optical coverage) plus the cloudiest chip
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

from dataset import load_label_hw, load_s1_chw
from multimodal_dataset import Sen1Floods11MultimodalDataset
from s2_preprocessing import load_s2_chw, preprocess_s2_red_nir

NDVI_CMAP = LinearSegmentedColormap.from_list("ndvi_div", ["#8c510a", "#d9d9d9", "#1b7837"])
INVALID_FACE = "#9e9e9e"
LABEL_CMAP = ListedColormap(["#e8e4d8", "#1f5fbf"])  # non-water, water


def _show(ax, data, title, cmap, vmin, vmax, invalid=None, cbar_label=None):
    ax.set_facecolor(INVALID_FACE)
    arr = np.ma.masked_where(~np.isfinite(data) | (invalid if invalid is not None else False), data)
    cm = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap.copy()
    cm.set_bad(alpha=0.0)
    im = ax.imshow(arr, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    if invalid is not None and invalid.any():
        ax.contourf(invalid.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=7)


def render_chip(ds: Sen1Floods11MultimodalDataset, index: int, out_dir: Path) -> Path:
    prov = ds.provenance(index)
    chip_id = prov["chip_id"]
    _, s1_path, label_path = ds.pairs[index]
    s1 = load_s1_chw(s1_path)
    label = load_label_hw(label_path)
    s2 = preprocess_s2_red_nir(load_s2_chw(prov["s2_path"]), ds.cloud_config)
    invalid = ~s2.valid_mask
    labelled = (label == 0) | (label == 1)

    fig, axes = plt.subplots(1, 6, figsize=(26, 4.8))
    _show(axes[0], s1[0], "Sentinel-1 VV", "gray", -25, 0, cbar_label="dB")
    _show(axes[1], s1[1], "Sentinel-1 VH", "gray", -30, -5, cbar_label="dB")
    _show(axes[2], s2.red_reflectance, "Sentinel-2 B4 Red", "gray", 0, 0.3, invalid, "TOA reflectance")
    _show(axes[3], s2.nir_reflectance, "Sentinel-2 B8 NIR", "gray", 0, 0.5, invalid, "TOA reflectance")
    _show(axes[4], s2.ndvi, "NDVI (B8-B4)/(B8+B4)", NDVI_CMAP, -1, 1, invalid, "NDVI (TOA)")

    ax = axes[5]
    ax.set_facecolor(INVALID_FACE)
    ax.imshow(np.ma.masked_where(~labelled, (label == 1).astype(int)), cmap=LABEL_CMAP,
              vmin=0, vmax=1, interpolation="nearest")
    if (~labelled).any():
        ax.contourf((~labelled).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    ax.set_title("Hand-labelled water mask", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=[Patch(facecolor="#1f5fbf", label="Water (1)"),
                       Patch(facecolor="#e8e4d8", label="Non-water (0)"),
                       Patch(facecolor=INVALID_FACE, hatch="////", label="Nodata (-1)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=7, ncol=3, frameon=False)

    finite = s2.ndvi[np.isfinite(s2.ndvi)]
    ndvi_txt = f"NDVI mean {finite.mean():.3f}" if finite.size else "NDVI unavailable"
    fig.suptitle(
        f"{chip_id} ({prov['split']}) | event {prov['event']} | S1 {prov['s1_date']} / S2 {prov['s2_date']} "
        f"({prov['s2_minus_s1_days']:+d} d) | S2 valid {s2.valid_mask.mean():.1%}, "
        f"cloud-suspect {s2.cloud_suspect.mean():.1%}, nodata {s2.nodata.mean():.1%} | {ndvi_txt} | "
        f"hatched = invalid / not measured",
        fontsize=10)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{chip_id}_s1_s2_ndvi_mask.png"
    plt.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return out


def auto_select(manifest: Path, split: str) -> list[str]:
    rows = [r for r in csv.DictReader(manifest.open(encoding="utf-8")) if r["split"] == split and r.get("s2_valid_frac")]
    best: dict[str, dict] = {}
    for r in rows:
        if float(r["label_valid_frac"]) < 0.5:
            continue
        if r["event"] not in best or float(r["s2_valid_within_labelled_frac"]) > float(best[r["event"]]["s2_valid_within_labelled_frac"]):
            best[r["event"]] = r
    chips = [r["chip_id"] for r in best.values()]
    cloudiest = max(rows, key=lambda r: float(r["s2_cloud_suspect_frac"]))
    if cloudiest["chip_id"] not in chips:
        chips.append(cloudiest["chip_id"])
    return chips


def main() -> None:
    parser = argparse.ArgumentParser(description="Render real S1/S2/NDVI/mask previews")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--chips", nargs="*", default=None)
    parser.add_argument("--manifest", default="agents-devesh/ml/outputs/s2_audit/paired_manifest.csv")
    parser.add_argument("--output-dir", default="agents-devesh/ml/outputs/s2_previews")
    args = parser.parse_args()

    ds = Sen1Floods11MultimodalDataset(args.data_dir, args.split, require_s2=True)
    chips = args.chips or auto_select(Path(args.manifest), args.split)
    index = {chip: i for i, (chip, _, _) in enumerate(ds.pairs)}
    for chip in chips:
        if chip not in index:
            print(f"skip {chip}: not in {args.split} split (or all-nodata)")
            continue
        print(render_chip(ds, index[chip], Path(args.output_dir)))


if __name__ == "__main__":
    main()
