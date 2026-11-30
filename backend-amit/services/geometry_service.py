"""Checks the field polygon and finds its centre point (used for weather).

This is a fast pre-check with no GIS libraries (keeps the Lambda package small).
The geospatial engine (geospatial-snehendu/agropilot_geo/geometry.py) remains the
authoritative check: it uses shapely validity and an exact UTM area. The limits
here mirror its GeoConfig (min_field_ha=0.05, max_field_ha=500) so a farmer gets
an immediate 422 instead of a job that fails later.
"""
import math
from typing import List, Sequence, Tuple

MIN_AREA_HA = 0.05     # geospatial GeoConfig.min_field_ha (too few 10 m pixels below this)
MAX_AREA_HA = 500.0    # geospatial GeoConfig.max_field_ha
MAX_AREA_KM2 = MAX_AREA_HA / 100.0   # kept for backward compatibility (= 5.0 km2)
MAX_VERTICES = 1000    # guard for the O(n^2) self-intersection check; real fields need far fewer

Point = Tuple[float, float]


def _area_km2(ring: Sequence[Sequence[float]]) -> float:
    """Approximate area using the shoelace formula on a flat local map.

    Good enough for small fields. 1 degree latitude ~ 110.574 km;
    1 degree longitude ~ 111.32 km * cos(latitude).
    """
    lat0 = sum(p[1] for p in ring) / len(ring)
    kx = 111.32 * math.cos(math.radians(lat0))
    ky = 110.574
    pts = [(p[0] * kx, p[1] * ky) for p in ring]
    total = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def area_ha(coordinates: List[List[List[float]]]) -> float:
    """Approximate field area in hectares (outer ring only)."""
    return _area_km2(coordinates[0]) * 100.0


def _orient(a: Point, b: Point, c: Point) -> float:
    """> 0 if a->b->c turns left, < 0 if right, 0 if collinear."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    """True if p (already known collinear with a-b) lies within the a-b bounding box."""
    return (min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def _segments_touch(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True if closed segments p1-p2 and q1-q2 share at least one point."""
    d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    return ((d1 == 0 and _on_segment(q1, q2, p1)) or (d2 == 0 and _on_segment(q1, q2, p2))
            or (d3 == 0 and _on_segment(p1, p2, q1)) or (d4 == 0 and _on_segment(p1, p2, q2)))


def _folds_back(a: Point, b: Point, c: Point) -> bool:
    """Adjacent edges a-b and b-c overlap (the boundary doubles back on itself: a 'spike')."""
    if _orient(a, b, c) != 0:
        return False
    return (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) < 0


def _self_intersects(pts: List[Point]) -> bool:
    """pts is a closed ring (first == last) with no consecutive duplicates."""
    n = len(pts) - 1   # number of edges
    edges = [(pts[i], pts[i + 1]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1:                       # share pts[i+1]
                if _folds_back(edges[i][0], edges[i][1], edges[j][1]):
                    return True
            elif i == 0 and j == n - 1:          # last edge meets first edge at pts[0]
                if _folds_back(edges[j][0], edges[j][1], edges[i][1]):
                    return True
            elif _segments_touch(edges[i][0], edges[i][1], edges[j][0], edges[j][1]):
                return True
    return False


def validate_polygon(coordinates: List[List[List[float]]]) -> List[str]:
    """Return a list of problems (empty list = polygon is acceptable)."""
    errors: List[str] = []
    if len(coordinates) != 1:
        return ["Exactly one outer ring is required (holes are not supported)."]
    ring = coordinates[0]
    if len(ring) < 4:
        return ["A polygon needs at least 4 points (first point repeated at the end)."]
    if len(ring) > MAX_VERTICES:
        return [f"The field boundary has {len(ring)} points; the maximum is {MAX_VERTICES}."]
    for i, p in enumerate(ring):
        if len(p) < 2 or not all(math.isfinite(v) for v in p[:2]):
            return [f"Point {i} must be [longitude, latitude] with finite numbers."]
        if not (-180 <= p[0] <= 180) or not (-90 <= p[1] <= 90):
            errors.append(f"Point {i} is outside valid longitude/latitude range.")
    if ring[0][:2] != ring[-1][:2]:
        errors.append("Polygon is not closed: the last point must equal the first.")
    if errors:
        return errors

    # Drop consecutive repeated points (map drawing tools sometimes emit them).
    pts: List[Point] = []
    for p in ring:
        pt = (float(p[0]), float(p[1]))
        if not pts or pts[-1] != pt:
            pts.append(pt)
    if len(pts) < 4:
        return ["A polygon needs at least 3 distinct corner points."]
    if _self_intersects(pts):
        return ["The field boundary crosses or touches itself. Redraw it as one simple outline."]

    area = area_ha(coordinates)
    if area <= 0:
        errors.append("Polygon has zero area.")
    elif area < MIN_AREA_HA:
        errors.append(f"Field is too small ({area:.3f} ha); minimum is {MIN_AREA_HA} ha "
                      "(too few 10 m satellite pixels for a reliable estimate).")
    elif area > MAX_AREA_HA:
        errors.append(f"Field is too large ({area / 100.0:.2f} km2); maximum is {MAX_AREA_KM2} km2.")
    return errors


def polygon_centroid(coordinates: List[List[List[float]]]) -> Tuple[float, float]:
    """Return (latitude, longitude): simple average of the corner points.

    Skips the last point because it repeats the first. Fine for small fields.
    """
    ring = coordinates[0][:-1]
    lon = sum(p[0] for p in ring) / len(ring)
    lat = sum(p[1] for p in ring) / len(ring)
    return lat, lon
