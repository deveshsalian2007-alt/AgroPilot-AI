"""Field-level predicted-surface-water statistics (no GDAL/shapely/pyproj).

``field_water_statistics(water_mask, valid_mask, field_geojson, georef)`` returns the
field area, the predicted-water area inside the field and its percentage.

Area method (EPSG:4326 rasters, the Sen1Floods11 format):
  Coordinates are mapped to the WGS84 *authalic* (equal-area) cylindrical projection
  x = R_q * lon, y = R_q * sin(beta), where beta is the authalic latitude. This map is
  exactly equal-area, and lon/lat pixel cells are exact rectangles in it, so pixel
  cell areas are exact on the WGS84 ellipsoid. Each cell is clipped exactly against
  the field polygon (Sutherland-Hodgman against the convex cell), giving fractional
  coverage instead of centre-point sampling. Polygon edges are treated as straight in
  this projection (not geodesics): negligible for field-sized polygons (< few km).

Projected rasters: WGS84 UTM grids (EPSG:326zz/327zz, e.g. Google Earth Engine exports)
accept a WGS84 (EPSG:4326) GeoJSON polygon, which is densified along its lon/lat edges and
projected with ``geo_projection`` (Krueger series, sub-millimetre). A polygon already in
the raster's own CRS is used as is. Planar areas are then reported with a warning (UTM is
conformal, not equal-area; scale error up to ~0.1 % within a zone). Any other CRS pair
requires PROJ (pyproj), which is not installed, so it raises instead of guessing.

Exact coverage is computed only for pixel cells that a polygon edge passes through (found
by sampling every edge at a quarter pixel and dilating by one cell); every other cell lies
wholly inside or wholly outside, decided by its centre. The result equals clipping every
cell, but scales with the field perimeter instead of perimeter x area.

The result describes *predicted surface water* only; it is not crop- or flood-damage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field
from typing import Optional

import numpy as np

from geo_projection import central_meridian, lonlat_to_utm, utm_zone_of_epsg
from geotiff_io import GeoReference

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_E = math.sqrt(WGS84_E2)
MIN_COVERAGE_M2 = 1e-6
SCOPE_NOTICE = ("Predicted surface water inside the field boundary from Sentinel-1 segmentation. "
                "This is not a measurement of crop damage or flood damage.")


def _q(lat_rad: np.ndarray | float) -> np.ndarray | float:
    """Authalic q(phi) for WGS84 (Snyder 1987, eq. 3-12)."""
    s = np.sin(lat_rad)
    return (1 - WGS84_E2) * (s / (1 - WGS84_E2 * s * s)
                             - (1 / (2 * WGS84_E)) * np.log((1 - WGS84_E * s) / (1 + WGS84_E * s)))


Q_POLE = float(_q(math.pi / 2))
R_AUTHALIC = WGS84_A * math.sqrt(Q_POLE / 2)


def ellipsoid_surface_area_m2() -> float:
    """Total WGS84 ellipsoid surface area from the authalic radius (sanity check)."""
    return 4 * math.pi * R_AUTHALIC ** 2


def lonlat_to_equal_area(lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact equal-area cylindrical coordinates (metres) on the WGS84 authalic sphere."""
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    return R_AUTHALIC * lon, R_AUTHALIC * (_q(lat) / Q_POLE)


def lonlat_cell_area_m2(lon0: float, lon1: float, lat0: float, lat1: float) -> float:
    """Exact ellipsoidal area of a lon/lat rectangle (degrees)."""
    return abs((WGS84_A ** 2 / 2) * math.radians(lon1 - lon0) * (float(_q(math.radians(lat1)))
                                                                   - float(_q(math.radians(lat0)))))


# ---------------------------------------------------------------- polygon helpers
def _shoelace(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _clip_ring_to_rect(ring: list[tuple[float, float]], x0: float, x1: float,
                       y0: float, y1: float) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of a (possibly concave) ring against a rectangle."""
    def clip(pts, inside, intersect):
        out = []
        n = len(pts)
        for i in range(n):
            cur, prev = pts[i], pts[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(intersect(prev, cur))
        return out

    def ix(x):
        return lambda p, q: (x, p[1] + (q[1] - p[1]) * (x - p[0]) / (q[0] - p[0]))

    def iy(y):
        return lambda p, q: (p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1]), y)

    pts = ring
    for inside, inter in ((lambda p: p[0] >= x0, ix(x0)), (lambda p: p[0] <= x1, ix(x1)),
                          (lambda p: p[1] >= y0, iy(y0)), (lambda p: p[1] <= y1, iy(y1))):
        if not pts:
            break
        pts = clip(pts, inside, inter)
    return pts


def _segments_intersect(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(v) < 1e-18 else (1 if v > 0 else -1)
    o1, o2, o3, o4 = orient(p1, p2, p3), orient(p1, p2, p4), orient(p3, p4, p1), orient(p3, p4, p2)
    return o1 * o2 < 0 and o3 * o4 < 0


def _check_ring_simple(ring: np.ndarray, label: str) -> None:
    pts = [tuple(p) for p in ring]
    n = len(pts)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent via closure
            if _segments_intersect(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                raise ValueError(f"Invalid field geometry: {label} self-intersects")


def parse_field_polygon(geojson: dict, geographic: bool = True) -> list[list[np.ndarray]]:
    """Validate a GeoJSON Polygon/MultiPolygon (or Feature) -> list of [outer, *holes] rings.

    Rings are returned open (closing vertex removed), shape (n, 2) as (x/lon, y/lat).
    A FeatureCollection is accepted only if it holds exactly one feature.
    """
    if not isinstance(geojson, dict):
        raise ValueError("Invalid field geometry: expected a GeoJSON object")
    if geojson.get("type") == "FeatureCollection":
        feats = geojson.get("features") or []
        if len(feats) != 1:
            raise ValueError(f"Invalid field geometry: FeatureCollection must hold exactly one field, has {len(feats)}")
        geojson = feats[0]
    if geojson.get("type") == "Feature":
        geojson = geojson.get("geometry") or {}
    gtype = geojson.get("type")
    if gtype == "Polygon":
        polygons = [geojson.get("coordinates")]
    elif gtype == "MultiPolygon":
        polygons = geojson.get("coordinates")
    else:
        raise ValueError(f"Invalid field geometry: expected Polygon/MultiPolygon, got {gtype!r}")
    if not polygons:
        raise ValueError("Invalid field geometry: empty coordinates")
    parsed = []
    for p_idx, rings in enumerate(polygons):
        if not rings:
            raise ValueError("Invalid field geometry: polygon without rings")
        out_rings = []
        for r_idx, ring in enumerate(rings):
            arr = np.asarray(ring, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 4:
                raise ValueError("Invalid field geometry: each ring needs >= 4 [x, y] positions")
            arr = arr[:, :2]
            if not np.isfinite(arr).all():
                raise ValueError("Invalid field geometry: non-finite coordinate")
            if not np.allclose(arr[0], arr[-1]):
                raise ValueError("Invalid field geometry: ring is not closed")
            if geographic and ((np.abs(arr[:, 0]) > 180).any() or (np.abs(arr[:, 1]) > 90).any()):
                raise ValueError("Invalid field geometry: lon/lat out of range (expected [lon, lat] order)")
            arr = arr[:-1]
            label = f"polygon {p_idx} ring {r_idx}"
            if abs(_shoelace(arr)) == 0:
                raise ValueError(f"Invalid field geometry: {label} has zero area")
            _check_ring_simple(arr, label)
            out_rings.append(arr)
        parsed.append(out_rings)
    return parsed


def _normalize_epsg(crs: str | int | None) -> Optional[int]:
    if crs is None:
        return None
    if isinstance(crs, int):
        return crs
    s = str(crs).upper().replace("URN:OGC:DEF:CRS:", "")
    if s in ("OGC:1.3:CRS84", "CRS84", "OGC::CRS84"):
        return 4326  # lon/lat axis order, as GeoJSON uses
    if s.startswith("EPSG:"):
        return int(s.split(":")[-1])
    raise ValueError(f"Unrecognised CRS {crs!r}")


DENSIFY_MAX_DEG = 1e-4          # ~11 m: max lon/lat edge step before projecting to UTM
UTM_ZONE_WARN_DEG = 3.5         # field further than this from the zone's central meridian -> warning


@dataclass
class FieldCoverage:
    """Where a field polygon lies on a raster grid.

    ``coverage_m2[r, c]`` is the area (m2, method below) of window cell (r, c) inside the
    field; the window starts at raster cell (``row0``, ``col0``). An empty window (shape
    (0, 0)) means the field does not overlap the raster at all.
    """

    row0: int
    col0: int
    coverage_m2: np.ndarray
    cell_area_m2: np.ndarray
    centre_inside: np.ndarray
    field_area_m2: float
    raster_epsg: int
    polygon_epsg: int
    method: str
    rings_raster_crs: list            # [[outer, *holes], ...] in raster CRS coordinates (open rings)
    warnings: list = dc_field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return self.coverage_m2.shape

    def window_slices(self) -> tuple[slice, slice]:
        h, w = self.coverage_m2.shape
        return slice(self.row0, self.row0 + h), slice(self.col0, self.col0 + w)


def _densify_ring(ring: np.ndarray, max_step: float) -> np.ndarray:
    pts = []
    n = len(ring)
    for i in range(n):
        p, q = ring[i], ring[(i + 1) % n]
        k = max(1, int(math.ceil(float(np.max(np.abs(q - p))) / max_step)))
        t = np.arange(k)[:, None] / k
        pts.append(p + t * (q - p))
    return np.concatenate(pts)


def _points_in_ring(px: np.ndarray, py: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Even-odd crossing test of points against one ring (vectorised over points)."""
    inside = np.zeros(px.shape, dtype=bool)
    x, y = ring[:, 0], ring[:, 1]
    xj, yj = np.roll(x, 1), np.roll(y, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(len(ring)):
            straddle = (y[i] > py) != (yj[i] > py)
            if not straddle.any():
                continue
            xcross = (xj[i] - x[i]) * (py - y[i]) / (yj[i] - y[i]) + x[i]
            inside ^= straddle & (px < xcross)
    return inside


def field_coverage(field_geojson: dict, georef: GeoReference, polygon_crs: str | int = "EPSG:4326") -> FieldCoverage:
    """Exact per-cell coverage of a field polygon on the raster grid of ``georef``."""
    if georef is None:
        raise ValueError("Field statistics need a georeferenced raster; none available (not invented).")
    poly_epsg, raster_epsg = _normalize_epsg(polygon_crs), georef.epsg
    if raster_epsg is None:
        raise ValueError("Raster CRS is unknown; cannot place the field polygon.")
    utm = utm_zone_of_epsg(raster_epsg)
    if poly_epsg != raster_epsg and not (poly_epsg == 4326 and utm is not None):
        raise NotImplementedError(f"Polygon CRS EPSG:{poly_epsg} differs from raster CRS EPSG:{raster_epsg}; "
                                  "only WGS84 -> WGS84 UTM is supported without PROJ/pyproj.")
    polygons = parse_field_polygon(field_geojson, geographic=poly_epsg == 4326)
    warnings: list[str] = []

    a, _, c, _, e, f = georef.transform
    h, w = georef.shape
    if raster_epsg == 4326:
        def to_plane(xy: np.ndarray) -> np.ndarray:
            x, y = lonlat_to_equal_area(xy[:, 0], xy[:, 1])
            return np.stack([x, y], axis=1)
        rings_raster = polygons
        col_edges_x, _ = lonlat_to_equal_area(c + a * np.arange(w + 1), np.zeros(w + 1))
        _, row_edges_y = lonlat_to_equal_area(np.zeros(h + 1), f + e * np.arange(h + 1))
        method = "WGS84 authalic equal-area projection with exact per-pixel polygon clipping"
    else:
        if poly_epsg == 4326:
            zone, south = utm
            rings_raster = []
            for rings in polygons:
                out = []
                for ring in rings:
                    dense = _densify_ring(ring, DENSIFY_MAX_DEG)
                    x, y = lonlat_to_utm(dense[:, 0], dense[:, 1], zone, south)
                    out.append(np.stack([x, y], axis=1))
                rings_raster.append(out)
            lon_all = np.concatenate([r[:, 0] for rings in polygons for r in rings])
            off = float(np.max(np.abs(((lon_all - central_meridian(zone)) + 180) % 360 - 180)))
            if off > UTM_ZONE_WARN_DEG:
                warnings.append(f"Field lies {off:.1f} deg from the central meridian of UTM zone {zone}; "
                                "projection is exact but planar area distortion is larger than within the zone.")
            method = (f"WGS84 polygon densified (<= {DENSIFY_MAX_DEG} deg steps) and projected to EPSG:{raster_epsg} "
                      "(Krueger 6th-order series); planar area with exact per-pixel polygon clipping")
        else:
            rings_raster = polygons
            method = f"planar area in EPSG:{raster_epsg} with exact per-pixel polygon clipping"
        to_plane = None
        col_edges_x = c + a * np.arange(w + 1)
        row_edges_y = f + e * np.arange(h + 1)
        warnings.append(f"Planar areas in projected CRS EPSG:{raster_epsg} are not guaranteed equal-area "
                        "(e.g. UTM scale error up to ~0.1 %).")

    planar = [[(to_plane(r) if to_plane else r) for r in rings] for rings in rings_raster]
    # Local origin: projected coordinates are ~1e7 m and shoelace sums lose precision there.
    origin = np.concatenate([r for rings in planar for r in rings]).min(axis=0)
    planar = [[r - origin for r in rings] for rings in planar]
    col_edges_x = col_edges_x - origin[0]
    row_edges_y = row_edges_y - origin[1]
    field_area = sum(abs(_shoelace(rings[0])) - sum(abs(_shoelace(hole)) for hole in rings[1:])
                     for rings in planar)
    if field_area <= 0:
        raise ValueError("Invalid field geometry: holes cover the whole polygon")

    all_pts = np.concatenate([r for rings in planar for r in rings])
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    cols = np.nonzero((col_edges_x[1:] > xmin) & (col_edges_x[:-1] < xmax))[0]
    rows = np.nonzero((row_edges_y[:-1] > ymin) & (row_edges_y[1:] < ymax))[0]  # rows go north->south
    empty = np.zeros((0, 0))
    if len(cols) == 0 or len(rows) == 0:
        return FieldCoverage(0, 0, empty, empty, empty.astype(bool), field_area, raster_epsg, poly_epsg, method,
                             rings_raster, warnings)
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    xe, ye = col_edges_x[c0:c1 + 1], row_edges_y[r0:r1 + 1]
    wh, ww = r1 - r0, c1 - c0
    cell_area = np.abs(np.outer(ye[1:] - ye[:-1], xe[1:] - xe[:-1]))

    # Centres: inside by even-odd over each polygon's rings; polygons are summed.
    cx, cy = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2)
    n_inside = np.zeros((wh, ww), dtype=np.int32)
    for rings in planar:
        par = np.zeros((wh, ww), dtype=bool)
        for ring in rings:
            par ^= _points_in_ring(cx, cy, ring)
        n_inside += par
    coverage = n_inside * cell_area

    # Cells crossed by an edge: sample edges at <= 1/4 of the smallest cell side, dilate by one cell.
    step = 0.25 * min(float(np.min(np.abs(np.diff(xe)))), float(np.min(np.abs(np.diff(ye)))))
    edge = np.zeros((wh, ww), dtype=bool)
    for rings in planar:
        for ring in rings:
            nxt = np.roll(ring, -1, axis=0)
            for p, q in zip(ring, nxt):
                k = max(2, int(math.ceil(float(np.hypot(*(q - p))) / step)) + 1)
                t = np.linspace(0.0, 1.0, k)[:, None]
                s = p + t * (q - p)
                ci = np.searchsorted(xe, s[:, 0]) - 1
                ri = np.searchsorted(-ye, -s[:, 1]) - 1
                ok = (ci >= 0) & (ci < ww) & (ri >= 0) & (ri < wh)
                edge[ri[ok], ci[ok]] = True
    dil = edge.copy()
    dil[1:, :] |= edge[:-1, :]
    dil[:-1, :] |= edge[1:, :]
    dil[:, 1:] |= dil[:, :-1].copy()
    dil[:, :-1] |= dil[:, 1:].copy()
    for rr, cc in zip(*np.nonzero(dil)):
        x0, x1 = xe[cc], xe[cc + 1]
        y0, y1 = min(ye[rr], ye[rr + 1]), max(ye[rr], ye[rr + 1])
        cov = 0.0
        for rings in planar:
            outer = _clip_ring_to_rect([tuple(p) for p in rings[0]], x0, x1, y0, y1)
            if len(outer) < 3:
                continue
            part = abs(_shoelace(np.asarray(outer)))
            for hole in rings[1:]:
                hc = _clip_ring_to_rect([tuple(p) for p in hole], x0, x1, y0, y1)
                if len(hc) >= 3:
                    part -= abs(_shoelace(np.asarray(hc)))
            cov += max(part, 0.0)
        coverage[rr, cc] = cov
    coverage[coverage <= MIN_COVERAGE_M2] = 0.0  # rounding slivers from vertices exactly on cell edges
    return FieldCoverage(r0, c0, coverage, cell_area, n_inside > 0, field_area, raster_epsg, poly_epsg, method,
                         rings_raster, warnings)


def coverage_statistics(cov: FieldCoverage, water_mask: np.ndarray, valid_mask: np.ndarray,
                        probability: Optional[np.ndarray] = None) -> dict:
    """Field statistics from a :class:`FieldCoverage` and full-raster boolean masks."""
    warnings = list(cov.warnings)
    field_area = cov.field_area_m2
    if cov.coverage_m2.size:
        rs, cs = cov.window_slices()
        wm, vm, covm = water_mask[rs, cs], valid_mask[rs, cs], cov.coverage_m2
        touched = covm > 0
        in_raster = float(covm.sum())
        observed_area = float(covm[vm].sum())
        water_area = float(covm[vm & wm].sum())
        pixels_touched, water_px = int(touched.sum()), int((touched & vm & wm).sum())
        centre = cov.centre_inside
        centre_px, centre_valid = int(centre.sum()), int((centre & vm).sum())
        centre_water = int((centre & vm & wm).sum())
        prob_stats = None
        if probability is not None and observed_area > 0:
            pm = probability[rs, cs]
            sel = vm & touched & np.isfinite(pm)
            wts, p = covm[sel], pm[sel].astype(np.float64)
            prob_stats = {
                "mean_probability": float(np.average(p, weights=wts)),
                "area_fraction_probability_ge_0_9": float(wts[p >= 0.9].sum() / wts.sum()),
                "area_fraction_probability_le_0_1": float(wts[p <= 0.1].sum() / wts.sum()),
                "area_fraction_probability_0_3_to_0_7": float(wts[(p >= 0.3) & (p < 0.7)].sum() / wts.sum()),
            }
    else:
        in_raster = observed_area = water_area = 0.0
        pixels_touched = water_px = centre_px = centre_valid = centre_water = 0
        prob_stats = None

    outside = max(field_area - in_raster, 0.0)
    nodata_area = max(in_raster - observed_area, 0.0)
    unobserved = outside + nodata_area
    if outside > 1e-6 * field_area:
        warnings.append(f"{100 * outside / field_area:.2f}% of the field lies outside the raster.")
    if nodata_area > 1e-6 * field_area:
        warnings.append(f"{100 * nodata_area / field_area:.2f}% of the field is nodata in the prediction.")
    if pixels_touched < 25:
        warnings.append("Field overlaps fewer than 25 pixels; percentages are coarse at this resolution.")
    if unobserved > 0.2 * field_area:
        warnings.append("More than 20% of the field is unobserved; treat the water percentage as inconclusive.")

    return {
        "field_area_m2": field_area,
        "field_area_ha": field_area / 1e4,
        "observed_area_m2": observed_area,
        "unobserved_area_m2": unobserved,
        "outside_raster_area_m2": outside,
        "nodata_area_m2": nodata_area,
        "predicted_water_area_m2": water_area,
        "predicted_water_area_ha": water_area / 1e4,
        # min() guards against sub-ppm rounding when the whole field is water
        "water_percent_of_field": min(100.0, 100.0 * water_area / field_area),
        "water_percent_of_observed": (100.0 * water_area / observed_area) if observed_area > 0 else None,
        "pixels_touched": pixels_touched,
        "water_pixels_touched": water_px,
        "pixels_centre_inside": centre_px,
        "valid_pixels_centre_inside": centre_valid,
        "water_pixels_centre_inside": centre_water,
        "probability": prob_stats,
        "raster_crs": f"EPSG:{cov.raster_epsg}",
        "polygon_crs": f"EPSG:{cov.polygon_epsg}",
        "method": cov.method,
        "warnings": warnings,
        "scope": SCOPE_NOTICE,
    }


def field_water_statistics(water_mask: np.ndarray, valid_mask: np.ndarray, field_geojson: dict,
                           georef: GeoReference, polygon_crs: str | int = "EPSG:4326",
                           probability: Optional[np.ndarray] = None) -> dict:
    """Area of the field, of predicted water inside it, and the water percentage.

    ``water_mask`` / ``valid_mask``: bool (H, W) on the grid described by ``georef``.
    GeoJSON coordinates are [x, y] = [lon, lat] for EPSG:4326 (RFC 7946 order).
    """
    if georef is None:
        raise ValueError("Field statistics need a georeferenced raster; none available (not invented).")
    if water_mask.shape != georef.shape or valid_mask.shape != georef.shape:
        raise ValueError(f"Mask shape {water_mask.shape} != raster shape {georef.shape}")
    return coverage_statistics(field_coverage(field_geojson, georef, polygon_crs), water_mask, valid_mask,
                               probability)


def bbox_polygon(xmin: float, ymin: float, xmax: float, ymax: float) -> dict:
    """GeoJSON Polygon for a bounding box (counter-clockwise, closed)."""
    return {"type": "Polygon", "coordinates": [[[xmin, ymin], [xmax, ymin], [xmax, ymax],
                                                 [xmin, ymax], [xmin, ymin]]]}
