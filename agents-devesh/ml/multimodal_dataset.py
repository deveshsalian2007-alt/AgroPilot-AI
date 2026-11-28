"""Paired Sentinel-1 + Sentinel-2 dataset for Sen1Floods11 hand-labelled chips.

Builds on :mod:`dataset` without changing the Sentinel-1-only pipeline:

- Same official split CSVs and the same chip list as ``Sen1Floods11Dataset``
  (chips are never dropped because Sentinel-2 is missing or cloudy, so S1-only
  and S1+S2 models are evaluated on identical pixels).
- Same crop / augmentation logic and RNG consumption order, so with the same
  seed the multimodal dataset produces the same crops and flips as the baseline.
- ``valid_mask`` (used by the loss and metrics) is identical to the S1 baseline:
  labelled pixel AND finite S1. Optical quality is reported separately in
  ``s2_valid_mask`` and never silently widens or narrows the evaluation mask.

Input channels (``image``):
    0 S1 VV (normalised dB)    1 S1 VH (normalised dB)
    2 S2 B4 Red (normalised TOA reflectance, 0.0 fill where invalid)
    3 S2 B8 NIR (normalised TOA reflectance, 0.0 fill where invalid)
    4 S2 validity mask (1 = genuine optical measurement)  -- optional
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from dataset import Sen1Floods11Dataset, load_label_hw, load_s1_chw, preprocess_s1
from s2_preprocessing import (
    DEFAULT_CLOUD_CONFIG,
    CloudHeuristicConfig,
    load_s2_chw,
    preprocess_s2_red_nir,
)

BASE_CHANNEL_NAMES = ("S1_VV", "S1_VH", "S2_B4_red", "S2_B8_nir")
VALIDITY_CHANNEL_NAME = "S2_valid_mask"
EVENT_METADATA_FILE = "metadata/Sen1Floods11_Metadata.geojson"

# Chip filename prefix -> event ``location`` in Sen1Floods11_Metadata.geojson.
# "Mekong" chips belong to the Cambodia event; this mapping is verified against
# chip georeferencing by ``validate_s2_pipeline.py`` (chip bbox inside event polygon).
CHIP_PREFIX_TO_EVENT = {"Mekong": "Cambodia"}


def channel_names(include_s2_validity_channel: bool) -> list[str]:
    names = list(BASE_CHANNEL_NAMES)
    if include_s2_validity_channel:
        names.append(VALIDITY_CHANNEL_NAME)
    return names


def chip_event_name(chip_id: str) -> str:
    prefix = chip_id.rsplit("_", 1)[0]
    return CHIP_PREFIX_TO_EVENT.get(prefix, prefix)


def load_event_metadata(data_dir: str | Path) -> dict[str, dict]:
    """Load official per-event metadata keyed by event location (dates, orbit)."""
    path = Path(data_dir) / EVENT_METADATA_FILE
    if not path.exists():
        return {}
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    events: dict[str, dict] = {}
    for feature in features:
        props = feature["properties"]
        s1 = date(*map(int, props["s1_date"].split("/")))
        s2 = date(*map(int, props["s2_date"].split("/")))
        events[props["location"]] = {
            "s1_date": s1.isoformat(),
            "s2_date": s2.isoformat(),
            "s2_minus_s1_days": (s2 - s1).days,
            "orbit": props.get("orbit"),
            "geometry": feature["geometry"],
        }
    return events


class Sen1Floods11MultimodalDataset(Sen1Floods11Dataset):
    """Sentinel-1 VV/VH + Sentinel-2 Red/NIR dataset with explicit validity masks."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        crop_size: Optional[int] = None,
        augment: bool = False,
        skip_all_nodata: bool = True,
        seed: int = 42,
        include_s2_validity_channel: bool = True,
        cloud_config: CloudHeuristicConfig = DEFAULT_CLOUD_CONFIG,
        require_s2: bool = False,
    ) -> None:
        super().__init__(data_dir, split, crop_size=crop_size, augment=augment,
                         skip_all_nodata=skip_all_nodata, seed=seed)
        self.include_s2_validity_channel = include_s2_validity_channel
        self.cloud_config = cloud_config
        self.channel_names = channel_names(include_s2_validity_channel)
        self.s2_dir = self.data_dir / "S2Hand"
        self.events = load_event_metadata(self.data_dir)
        self.s2_paths = [self.s2_dir / f"{chip_id}_S2Hand.tif" for chip_id, _, _ in self.pairs]
        missing = [p.name for p in self.s2_paths if not p.exists()]
        if require_s2 and missing:
            raise FileNotFoundError(f"{len(missing)} S2Hand files missing, e.g. {missing[:3]}")
        self.missing_s2 = missing

    @property
    def in_channels(self) -> int:
        return len(self.channel_names)

    def provenance(self, index: int) -> dict:
        """Per-chip data provenance (source files and official acquisition dates)."""
        chip_id, s1_path, label_path = self.pairs[index]
        event_name = chip_event_name(chip_id)
        event = self.events.get(event_name, {})
        s2_path = self.s2_paths[index]
        return {
            "chip_id": chip_id,
            "split": self.split,
            "event": event_name,
            "s1_date": event.get("s1_date"),
            "s2_date": event.get("s2_date"),
            "s2_minus_s1_days": event.get("s2_minus_s1_days"),
            "s1_path": str(s1_path),
            "s2_path": str(s2_path) if s2_path.exists() else None,
            "label_path": str(label_path),
            "source": "Sen1Floods11 v1.1 HandLabeled (gs://sen1floods11)",
            "s2_product_level": "L1C TOA reflectance x 10000",
            "cloud_heuristic": vars(self.cloud_config),
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        chip_id, s1_path, label_path = self.pairs[index]
        s1_raw = load_s1_chw(s1_path)
        label_raw = load_label_hw(label_path)
        s1_image, finite_mask = preprocess_s1(s1_raw)
        valid_mask = ((label_raw == 0) | (label_raw == 1)) & finite_mask
        target = (label_raw == 1).astype(np.float32)
        height, width = label_raw.shape

        s2_path = self.s2_paths[index]
        s2_available = s2_path.exists()
        if s2_available:
            s2 = preprocess_s2_red_nir(load_s2_chw(s2_path), self.cloud_config)
            if s2.valid_mask.shape != (height, width):
                raise ValueError(f"S2/label shape mismatch for {chip_id}: "
                                 f"{s2.valid_mask.shape} vs {(height, width)}")
            s2_input, s2_valid, ndvi = s2.normalized, s2.valid_mask, s2.ndvi
            cloud = s2.cloud_suspect
        else:
            # Missing observation stays missing: zero-fill input, all-False validity, NaN NDVI.
            s2_input = np.zeros((2, height, width), dtype=np.float32)
            s2_valid = np.zeros((height, width), dtype=bool)
            ndvi = np.full((height, width), np.nan, dtype=np.float32)
            cloud = np.zeros((height, width), dtype=bool)

        # Stack every spatial layer so crop/augment transform them identically.
        layers = [s1_image, s2_input, s2_valid[None].astype(np.float32),
                  ndvi[None], cloud[None].astype(np.float32)]
        stack = np.concatenate(layers, axis=0)

        if self.crop_size is not None:
            stack, target, valid_mask = self._crop(stack, target, valid_mask, self.crop_size)
        if self.augment:
            stack, target, valid_mask = self._augment(stack, target, valid_mask)

        s2_valid_t = stack[4] > 0.5
        image = stack[:5] if self.include_s2_validity_channel else stack[:4]

        return {
            "chip_id": chip_id,
            "image": torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)),
            "target": torch.from_numpy(np.ascontiguousarray(target)).unsqueeze(0),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(valid_mask)).unsqueeze(0),
            "s2_valid_mask": torch.from_numpy(np.ascontiguousarray(s2_valid_t)).unsqueeze(0),
            "s2_cloud_suspect": torch.from_numpy(np.ascontiguousarray(stack[6] > 0.5)).unsqueeze(0),
            "ndvi": torch.from_numpy(np.ascontiguousarray(stack[5], dtype=np.float32)).unsqueeze(0),
            "s2_available": torch.tensor(s2_available),
        }
