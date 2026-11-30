"""Sentinel-1 (VV + VH) water-segmentation inference for the Exp 2 S1-only U-Net.

Backend-facing interface::

    from inference import load_s1_model, predict_s1
    model = load_s1_model("agents-devesh/ml/checkpoints/exp2_seed7/unet_best.pt", device="auto")
    pred = predict_s1(model, s1_chw_db, threshold=0.5)   # s1_chw_db: float32 (2, H, W) in dB
    pred.probability   # float32 (H, W) in [0, 1], NaN where input invalid
    pred.water_mask    # bool (H, W), False where input invalid
    pred.valid_mask    # bool (H, W), True where both VV and VH are finite
    pred.summary()     # JSON-ready counts + warnings

Architecture (``unet.UNet``) and preprocessing (``dataset.preprocess_s1``) are reused
directly from the training code, so inference matches training/evaluation exactly.
Output is *surface-water segmentation*; it is not a crop- or flood-damage assessment.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from dataset import (S1_MEAN, S1_STD, VH_CLIP_MAX, VH_CLIP_MIN, VV_CLIP_MAX, VV_CLIP_MIN,
                     preprocess_s1)
from unet import UNet

DEFAULT_CHECKPOINT = "agents-devesh/ml/checkpoints/exp2_seed7/unet_best.pt"
DEFAULT_THRESHOLD = 0.5
INPUT_CHANNELS = ("S1_VV_dB", "S1_VH_dB")
NUM_LEVELS = 4            # train.py builds UNet(in_channels=2, base_channels=..., num_levels=4)
PAD_MULTIPLE = 2 ** NUM_LEVELS
ABOVE_CLIP_WARN = 0.02
BELOW_CLIP_WARN = 0.20
SCOPE_NOTICE = ("Surface-water segmentation from Sentinel-1 backscatter only. "
                "It is not a crop-damage or flood-damage assessment.")


def preprocessing_spec() -> dict:
    """The exact training preprocessing, for provenance in summaries."""
    return {"input_units": "sigma0 backscatter in dB (Sen1Floods11 S1Hand convention)",
            "clip_db": {"VV": [VV_CLIP_MIN, VV_CLIP_MAX], "VH": [VH_CLIP_MIN, VH_CLIP_MAX]},
            "standardize_mean": S1_MEAN.tolist(), "standardize_std": S1_STD.tolist(),
            "non_finite": "filled with clip minimum for the forward pass, then masked as nodata",
            "implementation": "dataset.preprocess_s1"}


@dataclass
class LoadedS1Model:
    model: torch.nn.Module
    device: torch.device
    checkpoint_path: str
    checkpoint_sha256: str
    epoch: Optional[int]
    base_channels: int
    train_args: dict
    val_metrics: dict

    @property
    def name(self) -> str:
        return f"s1_unet_{Path(self.checkpoint_path).parent.name}"

    def describe(self) -> dict:
        return {"name": self.name, "checkpoint": self.checkpoint_path,
                "checkpoint_sha256": self.checkpoint_sha256, "best_epoch": self.epoch,
                "architecture": {"type": "UNet", "in_channels": 2, "base_channels": self.base_channels,
                                 "num_levels": NUM_LEVELS},
                "input_channels": list(INPUT_CHANNELS),
                "training_seed": self.train_args.get("seed"),
                "stored_validation_metrics": {k: self.val_metrics[k] for k in
                                              ("iou", "dice", "precision", "recall") if k in self.val_metrics},
                "device": str(self.device)}


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(device)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_s1_model(checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
                  device: str | torch.device | None = "auto") -> LoadedS1Model:
    """Load an S1-only (2-channel) U-Net checkpoint saved by ``train.py``."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    dev = resolve_device(device)
    ckpt = torch.load(str(path), map_location=dev, weights_only=False)
    if "model_config" in ckpt:
        raise ValueError(f"{path} is a multimodal checkpoint ({ckpt['model_config'].get('channels')}); "
                         "this module serves the S1-only (VV, VH) model.")
    base_channels = int(ckpt.get("base_channels", 32))
    model = UNet(in_channels=2, base_channels=base_channels, num_levels=NUM_LEVELS)
    model.load_state_dict(ckpt["model_state_dict"])  # strict: fails on any architecture mismatch
    first = model.encoders[0].block[0].weight
    if first.shape[1] != 2:
        raise ValueError(f"Expected 2 input channels, checkpoint has {first.shape[1]}")
    model.to(dev).eval()
    return LoadedS1Model(model=model, device=dev, checkpoint_path=str(path).replace("\\", "/"),
                         checkpoint_sha256=_sha256(path), epoch=ckpt.get("epoch"),
                         base_channels=base_channels, train_args=dict(ckpt.get("args", {})),
                         val_metrics=dict(ckpt.get("val_metrics", {})))


@dataclass
class S1Prediction:
    probability: np.ndarray
    water_mask: np.ndarray
    valid_mask: np.ndarray
    threshold: float
    input_stats: dict
    warnings: list[str] = field(default_factory=list)

    MASK_NODATA = 255

    def mask_uint8(self) -> np.ndarray:
        """1 = predicted water, 0 = predicted not water, 255 = nodata (invalid input)."""
        out = np.full(self.water_mask.shape, self.MASK_NODATA, dtype=np.uint8)
        out[self.valid_mask] = self.water_mask[self.valid_mask].astype(np.uint8)
        return out

    def summary(self) -> dict:
        valid = int(self.valid_mask.sum())
        water = int(self.water_mask.sum())
        return {"threshold": self.threshold, "shape": list(self.water_mask.shape),
                "total_pixels": int(self.water_mask.size), "valid_pixels": valid,
                "nodata_pixels": int(self.water_mask.size - valid), "water_pixels": water,
                "water_fraction_of_valid": (water / valid) if valid else None,
                "input_stats": self.input_stats, "warnings": list(self.warnings),
                "scope": SCOPE_NOTICE}


def check_s1_input(s1_chw: np.ndarray) -> tuple[dict, list[str]]:
    """Validate shape/units of a (2, H, W) dB array. Raises on clearly wrong input."""
    if s1_chw.ndim != 3 or s1_chw.shape[0] != 2:
        raise ValueError(f"Expected (2, H, W) VV/VH array, got {s1_chw.shape}")
    h, w = s1_chw.shape[1:]
    if h < 1 or w < 1:
        raise ValueError(f"Empty image {s1_chw.shape}")
    warnings: list[str] = []
    stats: dict = {"shape": [2, int(h), int(w)], "dtype": str(s1_chw.dtype)}
    finite = np.isfinite(s1_chw[0]) & np.isfinite(s1_chw[1])
    stats["invalid_pixels"] = int((~finite).sum())
    if not finite.any():
        warnings.append("No valid (finite) VV/VH pixels; nothing was predicted.")
        return stats, warnings
    for b, name, lo, hi in ((0, "VV", VV_CLIP_MIN, VV_CLIP_MAX), (1, "VH", VH_CLIP_MIN, VH_CLIP_MAX)):
        vals = s1_chw[b][finite]
        if vals.min() >= 0.0:
            raise ValueError(f"{name} values are all >= 0 (min {vals.min():.4g}); input looks like linear "
                             "power, but the model expects sigma0 in dB (10*log10).")
        below, above = float((vals < lo).mean()), float((vals > hi).mean())
        stats[name] = {"median_db": float(np.median(vals)), "p01_db": float(np.percentile(vals, 1)),
                       "p99_db": float(np.percentile(vals, 99)), "fraction_below_clip": below,
                       "fraction_above_clip": above}
        # Limits from the 86 validation chips: above-clip <= 0.7 %, below-clip <= 9.4 % per chip
        # (very dark calm water). Values are clipped exactly as in training either way.
        if above > ABOVE_CLIP_WARN:
            warnings.append(f"{100 * above:.1f}% of {name} pixels are brighter than the training clip maximum "
                            f"({hi} dB); check calibration/units (expected sigma0 dB).")
        if below > BELOW_CLIP_WARN:
            warnings.append(f"{100 * below:.1f}% of {name} pixels are darker than the training clip minimum "
                            f"({lo} dB); unusual for Sen1Floods11-like data, check noise floor/calibration.")
    if stats["invalid_pixels"]:
        warnings.append(f"{stats['invalid_pixels']} pixels have non-finite VV/VH and are reported as nodata.")
    return stats, warnings


def _forward_tile(model: torch.nn.Module, tile: np.ndarray, device: torch.device, use_amp: bool) -> np.ndarray:
    _, h, w = tile.shape
    ph, pw = (-h) % PAD_MULTIPLE, (-w) % PAD_MULTIPLE
    x = torch.from_numpy(np.ascontiguousarray(tile)).unsqueeze(0).to(device)
    if ph or pw:  # only for sizes not divisible by 16; 512x512 chips are never padded
        mode = "reflect" if (h > ph and w > pw) else "replicate"
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode=mode)
    with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
        logits = model(x)
    return torch.sigmoid(logits.float())[0, 0, :h, :w].cpu().numpy()


@torch.no_grad()
def predict_probability(loaded: LoadedS1Model, normalized: np.ndarray, tile_size: int = 512,
                        tile_overlap: int = 64, use_amp: bool = False) -> np.ndarray:
    """Probability map for a normalized (2, H, W) array; tiles images larger than ``tile_size``."""
    _, h, w = normalized.shape
    if h <= tile_size and w <= tile_size:
        return _forward_tile(loaded.model, normalized, loaded.device, use_amp)
    if not 0 <= tile_overlap < tile_size or tile_overlap % 2:
        raise ValueError("tile_overlap must be even and smaller than tile_size")
    stride, half = tile_size - tile_overlap, tile_overlap // 2

    def starts(n: int) -> list[int]:
        if n <= tile_size:
            return [0]
        s = list(range(0, n - tile_size, stride))
        return s + [n - tile_size]

    prob = np.full((h, w), np.nan, dtype=np.float32)
    for top in starts(h):
        for left in starts(w):
            th, tw = min(tile_size, h), min(tile_size, w)
            p = _forward_tile(loaded.model, normalized[:, top:top + th, left:left + tw], loaded.device, use_amp)
            r0 = half if top > 0 else 0
            r1 = th - half if top + th < h else th
            c0 = half if left > 0 else 0
            c1 = tw - half if left + tw < w else tw
            prob[top + r0:top + r1, left + c0:left + c1] = p[r0:r1, c0:c1]
    if np.isnan(prob).any():
        raise RuntimeError("Tiling left uncovered pixels")  # guard; should be unreachable
    return prob


def predict_s1(loaded: LoadedS1Model, s1_chw: np.ndarray, threshold: float = DEFAULT_THRESHOLD,
               tile_size: int = 512, tile_overlap: int = 64, use_amp: bool = False) -> S1Prediction:
    """Run water segmentation on a (2, H, W) VV/VH array in dB. Output keeps (H, W)."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    s1 = np.asarray(s1_chw, dtype=np.float32)
    stats, warnings = check_s1_input(s1)
    normalized, valid = preprocess_s1(s1)
    if valid.any():
        prob = predict_probability(loaded, normalized, tile_size, tile_overlap, use_amp)
    else:
        prob = np.zeros(valid.shape, dtype=np.float32)
    water = (prob >= threshold) & valid
    prob = np.where(valid, prob, np.nan).astype(np.float32)
    if use_amp:
        warnings.append("Mixed-precision inference enabled; results may differ slightly from fp32 evaluation.")
    return S1Prediction(probability=prob, water_mask=water, valid_mask=valid, threshold=float(threshold),
                        input_stats=stats, warnings=warnings)
