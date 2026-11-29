"""Field polygon validation and the 10 m analysis grid."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape
from shapely.validation import explain_validity

from .config import GeoConfig
from .errors import GeometryError


@dataclass(frozen=True)
class FieldGeometry:
    """A validated field boundary in WGS84 plus its local UTM projection."""

    geojson: dict[str, Any]
    utm_crs: str
    utm_geojson: dict[str, Any]
    area_ha: float
    centroid_lon: float
    centroid_lat: float
    bbox: tuple[float, float, float, float]  # west, south, east, north (degrees)

    @property
    def shapely(self):
        return shape(self.geojson)


@dataclass(frozen=True)
class AnalysisGrid:
    """Pixel grid every raster is resampled onto, so dates compare pixel-for-pixel."""

    crs: str
    transform: Affine
    width: int
    height: int
    field_mask: np.ndarray  # True inside the field polygon

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def field_pixels(self) -> int:
        return int(self.field_mask.sum())

    @property
    def resolution(self) -> float:
        return float(self.transform.a)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        t = self.transform  # north-up, no rotation
        return (t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f)


def _extract_polygon(geometry: Any) -> dict[str, Any]:
    if not isinstance(geometry, dict):
        raise GeometryError("Field geometry must be a GeoJSON object.")
    gtype = geometry.get("type")
    if gtype == "FeatureCollection":
        features = geometry.get("features") or []
        if len(features) != 1:
            raise GeometryError("FeatureCollection must contain exactly one field polygon.")
        return _extract_polygon(features[0])
    if gtype == "Feature":
        return _extract_polygon(geometry.get("geometry"))
    if gtype == "MultiPolygon":
        coords = geometry.get("coordinates") or []
        if len(coords) != 1:
            raise GeometryError("Draw one field at a time (MultiPolygon with several parts is not supported).")
        return {"type": "Polygon", "coordinates": coords[0]}
    if gtype != "Polygon":
        raise GeometryError(f"Field geometry must be a Polygon, got '{gtype}'.")
    return geometry


def utm_crs_for(lon: float, lat: float) -> str:
    zone = int(math.floor((lon + 180.0) / 6.0)) % 60 + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def parse_field_geometry(geometry: Any, config: GeoConfig) -> FieldGeometry:
    """Validate a GeoJSON field polygon (lon/lat, EPSG:4326) and project it to UTM."""
    polygon = _extract_polygon(geometry)
    try:
        geom = shape(polygon)
    except Exception as exc:  # noqa: BLE001 - shapely raises several types
        raise GeometryError(f"Field polygon could not be parsed: {exc}") from exc

    if geom.is_empty:
        raise GeometryError("Field polygon is empty.")
    west, south, east, north = geom.bounds
    if not (-180.0 <= west <= east <= 180.0 and -90.0 <= south <= north <= 90.0):
        raise GeometryError("Coordinates must be [longitude, latitude] in degrees (EPSG:4326).")
    if not geom.is_valid:
        raise GeometryError(f"Field polygon is not valid: {explain_validity(geom)}.")

    centroid = geom.centroid
    utm = utm_crs_for(centroid.x, centroid.y)
    utm_geojson = transform_geom("EPSG:4326", utm, mapping(geom))
    area_ha = shape(utm_geojson).area / 10_000.0

    if area_ha < config.min_field_ha:
        raise GeometryError(
            f"Field area {area_ha:.3f} ha is below the minimum of {config.min_field_ha} ha "
            "(too few 10 m satellite pixels for a reliable estimate)."
        )
    if area_ha > config.max_field_ha:
        raise GeometryError(f"Field area {area_ha:.1f} ha exceeds the maximum of {config.max_field_ha} ha.")

    return FieldGeometry(
        geojson=mapping(geom),
        utm_crs=utm,
        utm_geojson=utm_geojson,
        area_ha=round(area_ha, 3),
        centroid_lon=round(centroid.x, 6),
        centroid_lat=round(centroid.y, 6),
        bbox=(west, south, east, north),
    )


def build_grid(field: FieldGeometry, config: GeoConfig) -> AnalysisGrid:
    """Create a north-up UTM grid snapped to the Sentinel 10 m lattice around the field."""
    res = config.resolution_m
    minx, miny, maxx, maxy = shape(field.utm_geojson).bounds
    minx = math.floor((minx - config.buffer_m) / res) * res
    miny = math.floor((miny - config.buffer_m) / res) * res
    maxx = math.ceil((maxx + config.buffer_m) / res) * res
    maxy = math.ceil((maxy + config.buffer_m) / res) * res
    width = int(round((maxx - minx) / res))
    height = int(round((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)

    mask = geometry_mask([field.utm_geojson], out_shape=(height, width), transform=transform, invert=True)
    if not mask.any():
        mask = geometry_mask(
            [field.utm_geojson], out_shape=(height, width), transform=transform, invert=True, all_touched=True
        )
    return AnalysisGrid(crs=field.utm_crs, transform=transform, width=width, height=height, field_mask=mask)
