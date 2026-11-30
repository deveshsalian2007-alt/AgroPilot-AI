"""Plots and reference-label comparison for S1 inference outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Error-map classes and colours (colour-blind-distinguishable blue / orange / purple).
ERROR_CLASSES = [("nodata", "#5a5a5a"), ("true negative", "#f0f0f0"), ("true positive (water)", "#2166ac"),
                 ("false positive", "#e66101"), ("false negative", "#7b3294")]
ERROR_CMAP = ListedColormap([c for _, c in ERROR_CLASSES])
MASK_CMAP = ListedColormap(["#5a5a5a", "#f0f0f0", "#2166ac"])  # nodata, not water, water


def error_map(pred: np.ndarray, label: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """0 nodata, 1 TN, 2 TP, 3 FP, 4 FN. ``label`` uses Sen1Floods11 codes (-1/0/1)."""
    truth = label == 1
    out = np.zeros(pred.shape, dtype=np.uint8)
    out[valid & ~pred & ~truth] = 1
    out[valid & pred & truth] = 2
    out[valid & pred & ~truth] = 3
    out[valid & ~pred & truth] = 4
    return out


def label_valid_mask(label: np.ndarray, input_valid: np.ndarray) -> np.ndarray:
    """Pixels used by evaluation: labelled (0/1) and finite S1 (same as training valid_mask)."""
    return ((label == 0) | (label == 1)) & input_valid


def compare_with_label(water: np.ndarray, input_valid: np.ndarray, label: np.ndarray) -> dict:
    valid = label_valid_mask(label, input_valid)
    truth = label == 1
    tp = int((water & truth & valid).sum())
    fp = int((water & ~truth & valid).sum())
    fn = int((~water & truth & valid).sum())
    tn = int((~water & ~truth & valid).sum())
    # Ratios are None (undefined) when their denominator is zero, e.g. a dry chip predicted dry.
    return {"evaluated_pixels": int(valid.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "label_water_pixels": int((truth & valid).sum())}


def plot_prediction(s1_db: np.ndarray, probability: np.ndarray, water: np.ndarray, input_valid: np.ndarray,
                    out_path: str | Path, title: str, label: Optional[np.ndarray] = None,
                    metrics: Optional[dict] = None) -> str:
    """VV, VH, probability, predicted mask (+ ground truth and FP/FN error map if a label is given)."""
    n = 6 if label is not None else 4
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.9))
    axes[0].imshow(np.where(np.isfinite(s1_db[0]), s1_db[0], np.nan), cmap="gray", vmin=-25, vmax=0)
    axes[0].set_title("S1 VV (dB, -25..0)")
    axes[1].imshow(np.where(np.isfinite(s1_db[1]), s1_db[1], np.nan), cmap="gray", vmin=-30, vmax=-5)
    axes[1].set_title("S1 VH (dB, -30..-5)")
    im = axes[2].imshow(probability, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("Water probability")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.02)
    pred_vis = np.where(input_valid, 1 + water.astype(np.uint8), 0)
    axes[3].imshow(pred_vis, cmap=MASK_CMAP, vmin=0, vmax=2, interpolation="nearest")
    axes[3].set_title("Predicted water mask")
    handles = [Patch(color="#2166ac", label="water"), Patch(color="#f0f0f0", label="not water"),
               Patch(color="#5a5a5a", label="nodata")]
    if label is not None:
        gt_vis = np.where(label == 1, 2, np.where(label == 0, 1, 0))
        axes[4].imshow(gt_vis, cmap=MASK_CMAP, vmin=0, vmax=2, interpolation="nearest")
        axes[4].set_title("Ground truth (hand label)")
        valid = label_valid_mask(label, input_valid)
        axes[5].imshow(error_map(water, label, valid), cmap=ERROR_CMAP, vmin=0, vmax=4, interpolation="nearest")
        sub = "Errors"
        if metrics:
            fmt = lambda v, d: "n/a" if v is None else f"{v:.{d}f}"
            sub += (f"  IoU {fmt(metrics['iou'], 3)}  P {fmt(metrics['precision'], 2)}"
                    f"  R {fmt(metrics['recall'], 2)}")
        axes[5].set_title(sub)
        handles = [Patch(color=c, label=name) for name, c in ERROR_CLASSES]
    for ax in axes:
        ax.axis("off")
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    return str(out_path).replace("\\", "/")


def plot_field_overlay(water: np.ndarray, input_valid: np.ndarray, field_geojson: dict, transform: tuple,
                       stats: list[dict], out_path: str | Path, title: str) -> str:
    """Predicted mask with field polygons drawn in pixel space (via the raster transform)."""
    a, _, c, _, e, f = transform
    features = field_geojson["features"] if field_geojson.get("type") == "FeatureCollection" else [field_geojson]
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.imshow(np.where(input_valid, 1 + water.astype(np.uint8), 0), cmap=MASK_CMAP, vmin=0, vmax=2,
              interpolation="nearest")
    h, w = water.shape
    for feat, st in zip(features, stats):
        geom = feat.get("geometry", feat)
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for rings in polys:
            for ring in rings:
                xy = np.asarray(ring, dtype=float)[:, :2]
                ax.plot((xy[:, 0] - c) / a, (xy[:, 1] - f) / e, color="#d6a400", lw=1.8)
        xy = np.asarray(polys[0][0], dtype=float)[:, :2]
        cx, top = (xy[:, 0].mean() - c) / a, ((xy[:, 1] - f) / e).min()
        ax.annotate(f"{st['feature_id']}\n{st['field_area_ha']:.2f} ha, water {st['water_percent_of_field']:.1f}%",
                    (cx, top - 3), fontsize=7.5, color="#111111", ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d6a400", alpha=0.85))
    ax.set_xlim(-0.5, max(w - 0.5, ax.get_xlim()[1]))
    ax.set_ylim(max(h - 0.5, ax.get_ylim()[0]), -0.5)
    ax.set_title(title, fontsize=9)
    ax.legend(handles=[Patch(color="#2166ac", label="predicted water"), Patch(color="#f0f0f0", label="not water"),
                       Patch(color="#5a5a5a", label="nodata"), Patch(fc="none", ec="#d6a400", label="field polygon")],
              loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return str(out_path).replace("\\", "/")
