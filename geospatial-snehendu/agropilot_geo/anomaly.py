"""Historical NDVI comparison and vegetation-change flags.

All comparisons use scenes masked and resampled identically onto the same
10 m grid. A flagged decline is a *monitoring indicator* for field inspection.
In paddy it can equally reflect harvest, flooding or residual cloud, and it is
never a disease diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import GeoConfig
from .ndvi import SceneResult

METHOD = "median_diff"


@dataclass
class ChangeResult:
    method: Optional[str] = None
    earliest_date: Optional[str] = None
    latest_date: Optional[str] = None
    absolute: Optional[float] = None
    percent: Optional[float] = None
    previous_date: Optional[str] = None
    recent_absolute: Optional[float] = None
    recent_percent: Optional[float] = None
    pixel_decline_fraction: Optional[float] = None
    vegetation_status: str = "INSUFFICIENT_DATA"
    period_trend: str = "INSUFFICIENT_DATA"
    notes: list[str] = field(default_factory=list)
    change_map: Optional[np.ndarray] = None  # latest - previous NDVI where both valid

    def summary(self) -> dict:
        return {
            "method": self.method,
            "earliest_date": self.earliest_date,
            "latest_date": self.latest_date,
            "period_absolute": self.absolute,
            "period_percent": self.percent,
            "period_trend": self.period_trend,
            "previous_date": self.previous_date,
            "recent_absolute": self.recent_absolute,
            "recent_percent": self.recent_percent,
            "pixel_decline_fraction": self.pixel_decline_fraction,
            "vegetation_status": self.vegetation_status,
            "notes": list(self.notes),
        }


def _diff(later: float, earlier: float, config: GeoConfig) -> tuple[float, Optional[float]]:
    absolute = round(later - earlier, 4)
    if abs(earlier) < config.near_zero_ndvi:
        return absolute, None
    return absolute, round(100.0 * absolute / abs(earlier), 2)


def _trend(absolute: Optional[float], config: GeoConfig) -> str:
    if absolute is None:
        return "INSUFFICIENT_DATA"
    if absolute <= config.decline_abs_threshold:
        return "DECLINE"
    if absolute >= config.increase_abs_threshold:
        return "INCREASE"
    return "STABLE"


def compare_observations(results: list[SceneResult], config: GeoConfig) -> ChangeResult:
    """Compare usable observations (any order). Uses field-median NDVI for robustness to edge pixels."""
    usable = sorted((r for r in results if r.usable and r.median is not None), key=lambda r: r.scene.date)
    out = ChangeResult()
    if len(usable) < 2:
        out.notes.append("Fewer than two usable observations; change cannot be computed.")
        return out

    first, prev, last = usable[0], usable[-2], usable[-1]
    out.method = METHOD
    out.earliest_date, out.latest_date, out.previous_date = first.scene.date, last.scene.date, prev.scene.date
    out.absolute, out.percent = _diff(last.median, first.median, config)
    out.recent_absolute, out.recent_percent = _diff(last.median, prev.median, config)
    if out.percent is None:
        out.notes.append("Earliest NDVI is near zero (bare or flooded field); percent change is not meaningful.")
    out.period_trend = _trend(out.absolute, config)

    if last.ndvi is not None and prev.ndvi is not None and last.valid_mask is not None and prev.valid_mask is not None:
        both = last.valid_mask & prev.valid_mask
        change = np.full(last.ndvi.shape, np.nan, dtype=np.float32)
        change[both] = last.ndvi[both] - prev.ndvi[both]
        out.change_map = change
        if both.sum() >= config.min_valid_pixels:
            out.pixel_decline_fraction = round(
                float((change[both] <= config.pixel_decline_threshold).sum()) / float(both.sum()), 3
            )

    recent = _trend(out.recent_absolute, config)
    decline_patch = (
        out.pixel_decline_fraction is not None and out.pixel_decline_fraction >= config.pixel_decline_fraction_flag
    )
    if recent == "DECLINE" or decline_patch:
        out.vegetation_status = "UNUSUAL_DECLINE"
        out.notes.append(
            "NDVI fell between the two most recent clear observations. Possible causes include crop stress, "
            "harvest, flooding, or undetected cloud/haze; inspect the field."
        )
    elif recent == "INCREASE":
        out.vegetation_status = "INCREASE"
    else:
        out.vegetation_status = "STABLE"
    return out
