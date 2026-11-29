"""Shared fixtures. Every raster here is SYNTHETIC test data, labelled as such in scene IDs."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pytest

GEO_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = GEO_DIR.parent
if str(GEO_DIR) not in sys.path:
    sys.path.insert(0, str(GEO_DIR))

from agropilot_geo.config import GeoConfig  # noqa: E402
from agropilot_geo.errors import DataSourceError  # noqa: E402
from agropilot_geo.geometry import build_grid, parse_field_geometry  # noqa: E402
from agropilot_geo.sentinel1 import S1Scene  # noqa: E402
from agropilot_geo.sentinel2 import BandAsset, S2Scene  # noqa: E402

# ~2.4 ha rectangle in the Cauvery delta (coordinates only; no real imagery is used in tests)
FIELD = {
    "type": "Polygon",
    "coordinates": [[[79.4200, 10.7800], [79.4215, 10.7800], [79.4215, 10.7813],
                     [79.4200, 10.7813], [79.4200, 10.7800]]],
}
SCALE, OFFSET = 1e-4, -0.1  # Earth Search raster:bands for processing baseline >= 04.00


def dn(reflectance: float | np.ndarray) -> np.ndarray:
    return np.round((np.asarray(reflectance) - OFFSET) / SCALE).astype(np.uint16)


def ndvi_bands(ndvi: float, nir: float = 0.40) -> tuple[float, float]:
    """Red/NIR reflectances that give the requested NDVI."""
    red = nir * (1 - ndvi) / (1 + ndvi)
    return red, nir


@pytest.fixture()
def config() -> GeoConfig:
    return GeoConfig(max_workers=2)


@pytest.fixture()
def field_geom(config):
    return parse_field_geometry(FIELD, config)


@pytest.fixture()
def grid(field_geom, config):
    return build_grid(field_geom, config)


@dataclass
class FakeS2Source:
    """In-memory Sentinel-2 source: arrays are already on the analysis grid."""

    scenes: list[S2Scene] = field(default_factory=list)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    failing: set[str] = field(default_factory=set)
    catalogue_down: bool = False
    name: str = "synthetic-s2"

    def add(self, when: str, grid, ndvi: float | np.ndarray, scl: int | np.ndarray = 4, nir: float = 0.40):
        sid = f"SYNTHETIC_S2_{when.replace('-', '')}"
        shape = grid.shape
        ndvi_arr = np.broadcast_to(np.asarray(ndvi, dtype=np.float64), shape)
        red, nir_r = ndvi_bands(ndvi_arr, nir)
        self.arrays[f"{sid}/red"] = dn(np.broadcast_to(red, shape))
        self.arrays[f"{sid}/nir"] = dn(np.broadcast_to(nir_r, shape))
        self.arrays[f"{sid}/scl"] = np.broadcast_to(np.asarray(scl, dtype=np.uint8), shape).copy()
        self.scenes.append(S2Scene(
            scene_id=sid, datetime=f"{when}T05:15:00Z", date=when, cloud_cover=10.0, platform="synthetic",
            processing_baseline="05.11",
            red=BandAsset(f"{sid}/red", SCALE, OFFSET, 0), nir=BandAsset(f"{sid}/nir", SCALE, OFFSET, 0),
            scl=BandAsset(f"{sid}/scl", 1.0, 0.0, 0),
        ))
        return sid

    def find_scenes(self, field_geom, start: date, end: date):
        if self.catalogue_down:
            raise DataSourceError("synthetic outage")
        return [s for s in self.scenes if start.isoformat() <= s.date <= end.isoformat()]

    def read_band(self, asset, grid):
        if asset.href in self.failing:
            raise DataSourceError(f"synthetic read failure {asset.href}")
        return self.arrays[asset.href]


@dataclass
class FakeS1Source:
    scenes: list[S1Scene] = field(default_factory=list)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    name: str = "synthetic-s1"

    def add(self, when: str, grid, vv_db: float | np.ndarray, orbit: int = 92):
        sid = f"SYNTHETIC_S1_{when.replace('-', '')}"
        self.arrays[sid] = np.broadcast_to(10 ** (np.asarray(vv_db, dtype=np.float32) / 10), grid.shape).astype(
            np.float32)
        self.scenes.append(S1Scene(sid, f"{when}T00:31:00Z", when, "descending", orbit, "synthetic", sid))
        return sid

    def find_scenes(self, field_geom, start, end):
        return sorted((s for s in self.scenes if start.isoformat() <= s.date <= end.isoformat()),
                      key=lambda s: s.date)

    def read_vv(self, scene, grid):
        return self.arrays[scene.scene_id]


@pytest.fixture()
def s2(grid):
    return FakeS2Source()


@pytest.fixture()
def s1(grid):
    return FakeS1Source()
