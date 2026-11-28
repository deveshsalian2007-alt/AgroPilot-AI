"""Exercise the real STAC-item parsing + rasterio/GDAL read path on local GeoTIFFs.

The files mimic Earth Search Sentinel-2 L2A COGs (UTM 44N, uint16 DN with the
-0.1 offset, 10 m bands, 20 m SCL) and Planetary Computer Sentinel-1 RTC
(float32 linear gamma0, nodata -32768). Values are SYNTHETIC.
"""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from agropilot_geo import analyse_field
from agropilot_geo.sentinel1 import StacS1Source
from agropilot_geo.sentinel2 import StacS2Source
from conftest import FIELD, dn, ndvi_bands

ORIGIN_X, ORIGIN_Y = 326000.0, 1193000.0  # UTM 44N block containing the test field
SIZE_10M = 200


class FakeStacClient:
    def __init__(self, items):
        self.items = items
        self.url = "file://synthetic-stac"

    def search(self, collection, intersects, start, end, **_):
        return [i for i in self.items if start.isoformat() <= i["properties"]["datetime"][:10] <= end.isoformat()]


def _write(path, arr, res, nodata):
    profile = {"driver": "GTiff", "width": arr.shape[1], "height": arr.shape[0], "count": 1, "dtype": arr.dtype.name,
               "crs": "EPSG:32644", "transform": from_origin(ORIGIN_X, ORIGIN_Y, res, res), "nodata": nodata,
               "tiled": True, "blockxsize": 64, "blockysize": 64, "compress": "deflate"}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)
    return str(path)


def _s2_item(tmp_path, when, ndvi, cloud_top_rows=0):
    red, nir = ndvi_bands(ndvi)
    d = tmp_path / when
    d.mkdir()
    scl = np.full((SIZE_10M // 2, SIZE_10M // 2), 4, dtype=np.uint8)
    scl[:cloud_top_rows, :] = 9
    raster = {"nodata": 0, "scale": 0.0001, "offset": -0.1}
    return {
        "id": f"SYNTHETIC_S2_{when}",
        "geometry": {"type": "Polygon", "coordinates": [[[79.3, 10.7], [79.5, 10.7], [79.5, 10.9], [79.3, 10.9],
                                                         [79.3, 10.7]]]},
        "properties": {"datetime": f"{when}T05:15:00Z", "eo:cloud_cover": 5.0, "s2:processing_baseline": "05.11"},
        "assets": {
            "red": {"href": _write(d / "B04.tif", np.full((SIZE_10M,) * 2, dn(red), np.uint16), 10, 0),
                    "raster:bands": [raster]},
            "nir": {"href": _write(d / "B08.tif", np.full((SIZE_10M,) * 2, dn(nir), np.uint16), 10, 0),
                    "raster:bands": [raster]},
            "scl": {"href": _write(d / "SCL.tif", scl, 20, 0), "raster:bands": [{"nodata": 0}]},
        },
    }


def _s1_item(tmp_path, when, vv_db):
    d = tmp_path / f"s1_{when}"
    d.mkdir()
    vv = np.full((SIZE_10M,) * 2, 10 ** (vv_db / 10), dtype=np.float32)
    vv[:5, :5] = -32768.0
    return {
        "id": f"SYNTHETIC_S1_{when}",
        "geometry": None,
        "properties": {"datetime": f"{when}T00:31:00Z", "sat:orbit_state": "descending", "sat:relative_orbit": 92,
                       "platform": "synthetic"},
        "assets": {"vv": {"href": _write(d / "vv.tif", vv, 10, -32768.0)}},
    }


def test_full_read_path_on_local_geotiffs(tmp_path, config):
    s2_items = [_s2_item(tmp_path, "2026-10-15", 0.70), _s2_item(tmp_path, "2026-11-20", 0.50),
                _s2_item(tmp_path, "2026-11-25", 0.70, cloud_top_rows=100)]
    s1_items = [_s1_item(tmp_path, d, -9.0) for d in ("2026-10-16", "2026-10-28", "2026-11-09")]
    s1_items.append(_s1_item(tmp_path, "2026-11-21", -22.0))
    s2 = StacS2Source(config, client=FakeStacClient(s2_items))
    s1 = StacS1Source(config, client=FakeStacClient(s1_items))

    out = tmp_path / "out"
    res = analyse_field(FIELD, "2026-10-01", "2026-11-26", "io-test", s2_source=s2, s1_source=s1, config=config,
                        output_dir=out)
    ev = res.evidence
    obs = ev["ndvi"]["observations"]
    assert [o["date"] for o in obs] == ["2026-10-15", "2026-11-20"]  # fully clouded 11-25 excluded
    assert obs[0]["median"] == pytest.approx(0.70, abs=5e-4) and obs[1]["median"] == pytest.approx(0.50, abs=5e-4)
    assert ev["imagery_quality"]["status"] == "USABLE" and ev["imagery_quality"]["valid_pixel_percent"] == 100.0
    assert "2026-11-25" in " ".join(ev["imagery_quality"]["limitations"])
    assert res.details["vegetation"]["vegetation_status"] == "UNUSUAL_DECLINE"
    assert ev["flood_analysis"]["status"] == "HIGH" and ev["flood_analysis"]["indicator"] == 1.0

    with rasterio.open(out / "ndvi_latest.tif") as src:
        assert src.crs.to_epsg() == 32644 and src.res == (10.0, 10.0)
        arr = src.read(1)
        assert np.nanmedian(arr) == pytest.approx(0.50, abs=5e-4)
    layers = res.details["maps"]
    assert set(layers) == {"ndvi_latest", "ndvi_change", "surface_water"}
    assert all((out / layer["png"]).exists() for layer in layers.values())
