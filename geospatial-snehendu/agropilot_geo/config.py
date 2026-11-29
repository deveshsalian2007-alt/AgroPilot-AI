"""Tunable, non-secret settings for the geospatial engine.

Nothing here is a credential: every data source used is public. Endpoints can
be overridden with environment variables for testing or mirrors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

PROCESSING_VERSION = "0.1.0"
SUPPORTED_CROPS = ("paddy",)


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass(frozen=True)
class GeoConfig:
    # Data sources (public, no authentication)
    s2_stac_url: str = field(
        default_factory=lambda: _env("AGROPILOT_S2_STAC_URL", "https://earth-search.aws.element84.com/v1")
    )
    s2_collection: str = "sentinel-2-l2a"
    s1_stac_url: str = field(
        default_factory=lambda: _env("AGROPILOT_S1_STAC_URL", "https://planetarycomputer.microsoft.com/api/stac/v1")
    )
    s1_collection: str = "sentinel-1-rtc"
    pc_token_url: str = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
    http_timeout_s: float = 30.0
    max_workers: int = 6

    # Analysis grid
    resolution_m: float = 10.0
    buffer_m: float = 30.0
    min_field_ha: float = 0.05
    max_field_ha: float = 500.0
    max_period_days: int = 400

    # Sentinel-2 scene selection and masking
    max_tile_cloud_cover: float = 80.0
    max_s2_scenes: int = 24
    scl_valid_classes: tuple[int, ...] = (4, 5, 6)  # vegetation, bare soil, water
    scl_cloud_classes: tuple[int, ...] = (3, 8, 9, 10)  # shadow, cloud medium/high, cirrus
    cloud_dilation_px: int = 2  # 20 m buffer around cloud/shadow at 10 m
    min_valid_pixel_percent: float = 60.0
    min_valid_pixels: int = 5
    stale_after_days: int = 20

    # Vegetation change flags (NDVI units)
    near_zero_ndvi: float = 0.05
    decline_abs_threshold: float = -0.10
    increase_abs_threshold: float = 0.10
    pixel_decline_threshold: float = -0.15
    pixel_decline_fraction_flag: float = 0.25

    # Sentinel-1 surface-water screening
    s1_reference_lookback_days: int = 90
    s1_reference_min_gap_days: int = 11
    s1_reference_count: int = 3
    s1_water_db_threshold: float = -18.0
    s1_change_db_threshold: float = -3.0
    s1_speckle_window: int = 3
    s1_stale_after_days: int = 14
    s1_min_valid_percent: float = 50.0
    flood_moderate_fraction: float = 0.10
    flood_high_fraction: float = 0.30


DEFAULT_CONFIG = GeoConfig()
