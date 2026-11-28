"""Sen1Floods11 dataset exploration script.

Reads downloaded S1Hand (VV/VH) and LabelHand GeoTIFF files.
Displays statistics and saves sample visualizations.

Usage:
    python agents-devesh/ml/explore_dataset.py [--data-dir agents-devesh/ml/data]
"""

import argparse
import os
import sys

import numpy as np

try:
    import tifffile
except ImportError:
    print("ERROR: tifffile not installed. Run: pip install tifffile")
    sys.exit(1)


def load_s1_image(path: str) -> np.ndarray | None:
    """Load a Sentinel-1 GeoTIFF (2 bands: VV, VH). Returns (H, W, 2) or None."""
    try:
        img = tifffile.imread(path)
        if img.ndim == 2:
            # Single band — shouldn't happen for S1Hand
            return img[:, :, np.newaxis]
        elif img.ndim == 3:
            if img.shape[0] == 2:
                # (2, H, W) -> (H, W, 2)
                return np.transpose(img, (1, 2, 0))
            elif img.shape[2] == 2:
                return img
            else:
                return img
        return img
    except Exception as e:
        print(f"  Error loading {path}: {e}")
        return None


def load_label(path: str) -> np.ndarray | None:
    """Load a LabelHand GeoTIFF (single band Int16). Returns (H, W) or None."""
    try:
        label = tifffile.imread(path)
        if label.ndim == 3:
            label = label[0] if label.shape[0] == 1 else label[:, :, 0]
        return label
    except Exception as e:
        print(f"  Error loading {path}: {e}")
        return None


def analyze_chip(s1_path: str, label_path: str, chip_name: str) -> dict | None:
    """Analyze a single chip. Returns stats dict or None on error."""
    s1 = load_s1_image(s1_path)
    label = load_label(label_path)

    if s1 is None or label is None:
        return None

    vv = s1[:, :, 0] if s1.shape[-1] >= 1 else None
    vh = s1[:, :, 1] if s1.shape[-1] >= 2 else None

    # Count label pixels
    nodata_px = int(np.sum(label == -1))
    water_px = int(np.sum(label == 1))
    nonwater_px = int(np.sum(label == 0))
    total_px = label.size
    other_px = total_px - nodata_px - water_px - nonwater_px

    stats = {
        "chip": chip_name,
        "s1_shape": list(s1.shape),
        "s1_dtype": str(s1.dtype),
        "label_shape": list(label.shape),
        "label_dtype": str(label.dtype),
        "water_pixels": water_px,
        "nonwater_pixels": nonwater_px,
        "nodata_pixels": nodata_px,
        "other_pixels": other_px,
        "total_pixels": total_px,
        "water_ratio": water_px / max(1, water_px + nonwater_px),
    }

    if vv is not None:
        finite = vv[np.isfinite(vv)]
        stats["vv_min"] = float(np.min(finite)) if finite.size > 0 else None
        stats["vv_max"] = float(np.max(finite)) if finite.size > 0 else None
        stats["vv_mean"] = float(np.mean(finite)) if finite.size > 0 else None
        stats["vv_nan_count"] = int(np.sum(~np.isfinite(vv)))

    if vh is not None:
        finite = vh[np.isfinite(vh)]
        stats["vh_min"] = float(np.min(finite)) if finite.size > 0 else None
        stats["vh_max"] = float(np.max(finite)) if finite.size > 0 else None
        stats["vh_mean"] = float(np.mean(finite)) if finite.size > 0 else None
        stats["vh_nan_count"] = int(np.sum(~np.isfinite(vh)))

    return stats


def save_visualization(s1_path: str, label_path: str, chip_name: str,
                        output_dir: str) -> bool:
    """Save VV, VH, and label visualization as PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping visualization")
        return False

    s1 = load_s1_image(s1_path)
    label = load_label(label_path)
    if s1 is None or label is None:
        return False

    vv = s1[:, :, 0] if s1.shape[-1] >= 1 else np.zeros_like(label, dtype=np.float32)
    vh = s1[:, :, 1] if s1.shape[-1] >= 2 else np.zeros_like(label, dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # VV band
    vv_disp = np.clip(vv, -30, 0)  # typical dB range for S1
    axes[0].imshow(vv_disp, cmap="gray")
    axes[0].set_title(f"VV (dB) — {chip_name}")
    axes[0].axis("off")

    # VH band
    vh_disp = np.clip(vh, -35, -5)
    axes[1].imshow(vh_disp, cmap="gray")
    axes[1].set_title(f"VH (dB) — {chip_name}")
    axes[1].axis("off")

    # Label mask
    label_vis = np.zeros((*label.shape, 3), dtype=np.uint8)
    label_vis[label == 0] = [0, 100, 0]    # green = non-water
    label_vis[label == 1] = [0, 0, 255]    # blue = water
    label_vis[label == -1] = [128, 128, 128]  # gray = nodata
    axes[2].imshow(label_vis)
    axes[2].set_title(f"Label — {chip_name}")
    axes[2].axis("off")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{chip_name}_preview.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Explore Sen1Floods11 dataset")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--max-chips", type=int, default=None,
                        help="Max chips to analyze (None = all)")
    parser.add_argument("--visualize", type=int, default=5,
                        help="Number of sample visualizations to save")
    args = parser.parse_args()

    s1_dir = os.path.join(args.data_dir, "S1Hand")
    label_dir = os.path.join(args.data_dir, "LabelHand")
    vis_dir = os.path.join(args.data_dir, "previews")

    if not os.path.isdir(s1_dir) or not os.path.isdir(label_dir):
        print(f"ERROR: Data directories not found. Expected:")
        print(f"  {s1_dir}")
        print(f"  {label_dir}")
        print("Run download_dataset.py first.")
        sys.exit(1)

    # Find matching pairs
    s1_files = {f.replace("_S1Hand.tif", ""): os.path.join(s1_dir, f)
                for f in os.listdir(s1_dir) if f.endswith("_S1Hand.tif")}
    label_files = {f.replace("_LabelHand.tif", ""): os.path.join(label_dir, f)
                   for f in os.listdir(label_dir) if f.endswith("_LabelHand.tif")}

    paired = sorted(set(s1_files.keys()) & set(label_files.keys()))
    s1_only = sorted(set(s1_files.keys()) - set(label_files.keys()))
    label_only = sorted(set(label_files.keys()) - set(s1_files.keys()))

    print(f"Found: {len(paired)} paired chips, "
          f"{len(s1_only)} S1-only, {len(label_only)} label-only")

    if not paired:
        print("No paired chips found. Check downloaded data.")
        sys.exit(1)

    if s1_only:
        print(f"  S1-only (no label): {s1_only[:5]}...")
    if label_only:
        print(f"  Label-only (no S1): {label_only[:5]}...")

    # Analyze chips
    chips_to_analyze = paired[:args.max_chips] if args.max_chips else paired
    all_stats = []
    total_water = 0
    total_nonwater = 0
    total_nodata = 0

    print(f"\nAnalyzing {len(chips_to_analyze)} chips...")
    for i, chip in enumerate(chips_to_analyze):
        stats = analyze_chip(s1_files[chip], label_files[chip], chip)
        if stats:
            all_stats.append(stats)
            total_water += stats["water_pixels"]
            total_nonwater += stats["nonwater_pixels"]
            total_nodata += stats["nodata_pixels"]

            if i < 3:
                print(f"\n  {chip}:")
                print(f"    S1: {stats['s1_shape']} {stats['s1_dtype']}")
                print(f"    Label: {stats['label_shape']} {stats['label_dtype']}")
                print(f"    Water: {stats['water_pixels']:,} | "
                      f"Non-water: {stats['nonwater_pixels']:,} | "
                      f"NoData: {stats['nodata_pixels']:,}")
                if stats.get("vv_min") is not None:
                    print(f"    VV range: [{stats['vv_min']:.2f}, {stats['vv_max']:.2f}] "
                          f"mean={stats['vv_mean']:.2f} NaN={stats['vv_nan_count']}")
                if stats.get("vh_min") is not None:
                    print(f"    VH range: [{stats['vh_min']:.2f}, {stats['vh_max']:.2f}] "
                          f"mean={stats['vh_mean']:.2f} NaN={stats['vh_nan_count']}")

        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{len(chips_to_analyze)} analyzed")

    # Summary
    total_valid = total_water + total_nonwater
    print(f"\n{'='*60}")
    print(f"DATASET SUMMARY")
    print(f"{'='*60}")
    print(f"Total paired chips: {len(all_stats)}")
    print(f"Total water pixels: {total_water:,}")
    print(f"Total non-water pixels: {total_nonwater:,}")
    print(f"Total nodata pixels: {total_nodata:,}")
    if total_valid > 0:
        print(f"Overall water ratio: {total_water / total_valid:.4f} "
              f"({total_water / total_valid * 100:.2f}%)")
        print(f"Class imbalance: 1:{total_nonwater / max(1, total_water):.1f} "
              f"(water : non-water)")

    # Value range summary
    if all_stats:
        vv_mins = [s["vv_min"] for s in all_stats if s.get("vv_min") is not None]
        vv_maxs = [s["vv_max"] for s in all_stats if s.get("vv_max") is not None]
        vh_mins = [s["vh_min"] for s in all_stats if s.get("vh_min") is not None]
        vh_maxs = [s["vh_max"] for s in all_stats if s.get("vh_max") is not None]

        if vv_mins:
            print(f"\nVV global range: [{min(vv_mins):.2f}, {max(vv_maxs):.2f}]")
        if vh_mins:
            print(f"VH global range: [{min(vh_mins):.2f}, {max(vh_maxs):.2f}]")

    # Save visualizations
    vis_count = min(args.visualize, len(paired))
    if vis_count > 0:
        print(f"\nSaving {vis_count} sample visualizations...")
        for chip in paired[:vis_count]:
            save_visualization(s1_files[chip], label_files[chip], chip, vis_dir)

    print("\nExploration complete.")


if __name__ == "__main__":
    main()
