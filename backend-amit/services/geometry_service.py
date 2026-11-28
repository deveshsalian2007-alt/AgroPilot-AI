"""Checks the field polygon and finds its centre point (used for weather)."""
import math
from typing import List, Tuple

MAX_AREA_KM2 = 5.0   # reject absurdly large "fields" (500 hectares)


def _area_km2(ring: List[List[float]]) -> float:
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


def validate_polygon(coordinates: List[List[List[float]]]) -> List[str]:
    """Return a list of problems (empty list = polygon is acceptable)."""
    errors: List[str] = []
    if len(coordinates) != 1:
        return ["Exactly one outer ring is required (holes are not supported)."]
    ring = coordinates[0]
    if len(ring) < 4:
        return ["A polygon needs at least 4 points (first point repeated at the end)."]
    for i, p in enumerate(ring):
        if len(p) < 2 or not all(math.isfinite(v) for v in p[:2]):
            return [f"Point {i} must be [longitude, latitude] with finite numbers."]
        if not (-180 <= p[0] <= 180) or not (-90 <= p[1] <= 90):
            errors.append(f"Point {i} is outside valid longitude/latitude range.")
    if ring[0][:2] != ring[-1][:2]:
        errors.append("Polygon is not closed: the last point must equal the first.")
    if errors:
        return errors
    area = _area_km2(ring)
    if area <= 0:
        errors.append("Polygon has zero area.")
    elif area > MAX_AREA_KM2:
        errors.append(f"Field is too large ({area:.2f} km2); maximum is {MAX_AREA_KM2} km2.")
    return errors


def polygon_centroid(coordinates: List[List[List[float]]]) -> Tuple[float, float]:
    """Return (latitude, longitude): simple average of the corner points.

    Skips the last point because it repeats the first. Fine for small fields.
    """
    ring = coordinates[0][:-1]
    lon = sum(p[0] for p in ring) / len(ring)
    lat = sum(p[1] for p in ring) / len(ring)
    return lat, lon
