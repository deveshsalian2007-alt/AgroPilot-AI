"""Sentinel-2 Level-2A scene discovery (STAC) and band access."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Optional, Protocol

import numpy as np
from shapely.geometry import shape

from .config import GeoConfig
from .geometry import AnalysisGrid, FieldGeometry
from .raster_io import read_band_on_grid
from .stac import StacClient, redact_url

RED_KEYS = ("red", "B04", "b04")
NIR_KEYS = ("nir", "B08", "b08")
SCL_KEYS = ("scl", "SCL")


@dataclass(frozen=True)
class BandAsset:
    href: str
    scale: float = 1.0
    offset: float = 0.0
    nodata: float = 0


@dataclass(frozen=True)
class S2Scene:
    scene_id: str
    datetime: str
    date: str
    cloud_cover: Optional[float]
    platform: Optional[str]
    processing_baseline: Optional[str]
    red: BandAsset
    nir: BandAsset
    scl: BandAsset
    footprint: Optional[dict[str, Any]] = None
    tile: Optional[str] = None

    def metadata(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "datetime": self.datetime,
            "tile": self.tile,
            "platform": self.platform,
            "tile_cloud_cover_percent": self.cloud_cover,
            "processing_baseline": self.processing_baseline,
            "red_href": redact_url(self.red.href),
            "nir_href": redact_url(self.nir.href),
            "scl_href": redact_url(self.scl.href),
            "reflectance_scale": self.red.scale,
            "reflectance_offset": self.red.offset,
        }


class S2Source(Protocol):
    name: str

    def find_scenes(self, field: FieldGeometry, start: date, end: date) -> list[S2Scene]: ...

    def read_band(self, asset: BandAsset, grid: AnalysisGrid) -> np.ndarray: ...


def _pick_asset(assets: dict[str, Any], keys: tuple[str, ...]) -> Optional[dict[str, Any]]:
    for key in keys:
        if key in assets and assets[key].get("href"):
            return assets[key]
    return None


def _baseline_offset(props: dict[str, Any]) -> float:
    """BOA_ADD_OFFSET of -1000 DN (= -0.1 reflectance) applies from processing baseline 04.00 (Jan 2022)."""
    baseline = props.get("s2:processing_baseline")
    try:
        if baseline is not None:
            return -0.1 if float(baseline) >= 4.0 else 0.0
    except (TypeError, ValueError):
        pass
    return -0.1 if str(props.get("datetime", ""))[:10] >= "2022-01-25" else 0.0


def _band_asset(asset: dict[str, Any], props: dict[str, Any], reflectance: bool) -> BandAsset:
    bands = asset.get("raster:bands") or [{}]
    info = bands[0] if bands else {}
    nodata = info.get("nodata", 0)
    if not reflectance:
        return BandAsset(href=asset["href"], nodata=nodata)
    if "scale" in info:
        # Trust the catalogue's own DN -> reflectance conversion (Earth Search: 0.0001, -0.1).
        return BandAsset(href=asset["href"], scale=float(info["scale"]), offset=float(info.get("offset", 0.0)),
                         nodata=nodata)
    return BandAsset(href=asset["href"], scale=1e-4, offset=_baseline_offset(props), nodata=nodata)


def scene_from_item(item: dict[str, Any]) -> Optional[S2Scene]:
    """Convert a STAC item to an S2Scene, or None if it lacks red/NIR/SCL assets."""
    assets = item.get("assets") or {}
    props = item.get("properties") or {}
    red, nir, scl = _pick_asset(assets, RED_KEYS), _pick_asset(assets, NIR_KEYS), _pick_asset(assets, SCL_KEYS)
    if not (red and nir and scl and props.get("datetime")):
        return None
    tile = props.get("s2:mgrs_tile") or props.get("grid:code")
    if not tile and props.get("mgrs:utm_zone"):
        tile = f"{props.get('mgrs:utm_zone')}{props.get('mgrs:latitude_band', '')}{props.get('mgrs:grid_square', '')}"
    return S2Scene(
        scene_id=str(item.get("id")),
        datetime=str(props["datetime"]),
        date=str(props["datetime"])[:10],
        cloud_cover=props.get("eo:cloud_cover"),
        platform=props.get("platform"),
        processing_baseline=props.get("s2:processing_baseline"),
        red=_band_asset(red, props, reflectance=True),
        nir=_band_asset(nir, props, reflectance=True),
        scl=_band_asset(scl, props, reflectance=False),
        footprint=item.get("geometry"),
        tile=str(tile) if tile else None,
    )


def select_scenes(scenes: list[S2Scene], field: FieldGeometry, config: GeoConfig) -> list[S2Scene]:
    """One scene per acquisition date (prefer the tile that fully covers the field), filtered and capped."""
    field_shape = field.shapely
    by_date: dict[str, list[S2Scene]] = {}
    for scene in scenes:
        if scene.cloud_cover is not None and scene.cloud_cover > config.max_tile_cloud_cover:
            continue
        by_date.setdefault(scene.date, []).append(scene)

    def rank(scene: S2Scene) -> tuple:
        contains, overlap = False, 0.0
        if scene.footprint:
            try:
                fp = shape(scene.footprint)
                contains = fp.contains(field_shape)
                overlap = fp.intersection(field_shape).area
            except Exception:  # noqa: BLE001 - malformed footprint: rank last
                pass
        cloud = scene.cloud_cover if scene.cloud_cover is not None else 101.0
        return (not contains, -overlap, cloud, scene.scene_id)

    chosen = [sorted(group, key=rank)[0] for _, group in sorted(by_date.items())]
    if len(chosen) > config.max_s2_scenes:
        idx = np.unique(np.linspace(0, len(chosen) - 1, config.max_s2_scenes).round().astype(int))
        chosen = [chosen[i] for i in idx]
    return chosen


class StacS2Source:
    """Sentinel-2 L2A Cloud-Optimised GeoTIFFs from a public STAC API (default: AWS Open Data / Earth Search)."""

    def __init__(self, config: GeoConfig, client: Optional[StacClient] = None):
        self.config = config
        self.client = client or StacClient(config.s2_stac_url, timeout=config.http_timeout_s)
        self.name = f"{self.client.url} [{config.s2_collection}]"

    def find_scenes(self, field: FieldGeometry, start: date, end: date) -> list[S2Scene]:
        items = self.client.search(self.config.s2_collection, field.geojson, start, end)
        scenes = [s for s in (scene_from_item(item) for item in items) if s is not None]
        return select_scenes(scenes, field, self.config)

    def read_band(self, asset: BandAsset, grid: AnalysisGrid) -> np.ndarray:
        return read_band_on_grid(asset.href, grid, nodata=asset.nodata, resampling="nearest")
