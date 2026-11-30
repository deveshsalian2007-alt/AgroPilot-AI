"""WGS84 <-> UTM (EPSG:326zz / 327zz) without PROJ/pyproj.

Transverse Mercator by the Krueger n-series to sixth order (Karney 2011, "Transverse
Mercator with an accuracy of a few nanometers", J. Geodesy 85:475-485, eqs. 7-11 and 35-36).
Within the usual UTM range (a few degrees from the central meridian) the series error is
far below a millimetre, i.e. negligible against 10 m Sentinel-1 pixels.

Used to place a farmer's WGS84 field polygon (GeoJSON) on a Sentinel-1 grid exported in
UTM (e.g. Google Earth Engine EPSG:32644). Only WGS84 UTM zones are supported; any other
projected CRS needs PROJ and is refused rather than guessed.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
K0 = 0.9996
FALSE_EASTING = 500_000.0
FALSE_NORTHING_SOUTH = 10_000_000.0

_N = WGS84_F / (2.0 - WGS84_F)
_E2 = WGS84_F * (2.0 - WGS84_F)
_E = math.sqrt(_E2)
_A_RECT = WGS84_A / (1.0 + _N) * (1.0 + _N ** 2 / 4.0 + _N ** 4 / 64.0 + _N ** 6 / 256.0)


def _series(n: float) -> tuple[list[float], list[float]]:
    n2, n3, n4, n5, n6 = n ** 2, n ** 3, n ** 4, n ** 5, n ** 6
    alpha = [
        n / 2 - 2 * n2 / 3 + 5 * n3 / 16 + 41 * n4 / 180 - 127 * n5 / 288 + 7891 * n6 / 37800,
        13 * n2 / 48 - 3 * n3 / 5 + 557 * n4 / 1440 + 281 * n5 / 630 - 1983433 * n6 / 1935360,
        61 * n3 / 240 - 103 * n4 / 140 + 15061 * n5 / 26880 + 167603 * n6 / 181440,
        49561 * n4 / 161280 - 179 * n5 / 168 + 6601661 * n6 / 7257600,
        34729 * n5 / 80640 - 3418889 * n6 / 1995840,
        212378941 * n6 / 319334400,
    ]
    beta = [
        n / 2 - 2 * n2 / 3 + 37 * n3 / 96 - n4 / 360 - 81 * n5 / 512 + 96199 * n6 / 604800,
        n2 / 48 + n3 / 15 - 437 * n4 / 1440 + 46 * n5 / 105 - 1118711 * n6 / 3870720,
        17 * n3 / 480 - 37 * n4 / 840 - 209 * n5 / 4480 + 5569 * n6 / 90720,
        4397 * n4 / 161280 - 11 * n5 / 504 - 830251 * n6 / 7257600,
        4583 * n5 / 161280 - 108847 * n6 / 3991680,
        20648693 * n6 / 638668800,
    ]
    return alpha, beta


_ALPHA, _BETA = _series(_N)


def utm_zone_of_epsg(epsg: Optional[int]) -> Optional[tuple[int, bool]]:
    """(zone, south) for a WGS84 UTM EPSG code, else None."""
    if epsg is None:
        return None
    if 32601 <= epsg <= 32660:
        return epsg - 32600, False
    if 32701 <= epsg <= 32760:
        return epsg - 32700, True
    return None


def central_meridian(zone: int) -> float:
    return -183.0 + 6.0 * zone


def lonlat_to_utm(lon_deg, lat_deg, zone: int, south: bool) -> tuple[np.ndarray, np.ndarray]:
    """Geographic WGS84 degrees -> UTM easting/northing (metres) in the given zone."""
    lon = np.asarray(lon_deg, dtype=np.float64)
    lat = np.asarray(lat_deg, dtype=np.float64)
    if (np.abs(lat) > 84.5).any():
        raise ValueError("UTM is not defined beyond 84.5 deg latitude")
    lam = np.radians(lon - central_meridian(zone))
    lam = (lam + np.pi) % (2 * np.pi) - np.pi
    phi = np.radians(lat)
    sphi = np.sin(phi)
    # conformal latitude via tau' = tan(chi)
    t = np.sinh(np.arctanh(sphi) - _E * np.arctanh(_E * sphi))
    xi_p = np.arctan2(t, np.cos(lam))
    eta_p = np.arctanh(np.sin(lam) / np.sqrt(1.0 + t * t))
    xi, eta = xi_p.copy(), eta_p.copy()
    for j, a in enumerate(_ALPHA, start=1):
        xi += a * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta += a * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    x = FALSE_EASTING + K0 * _A_RECT * eta
    y = K0 * _A_RECT * xi + (FALSE_NORTHING_SOUTH if south else 0.0)
    return x, y


def utm_to_lonlat(x, y, zone: int, south: bool) -> tuple[np.ndarray, np.ndarray]:
    """UTM easting/northing (metres) -> geographic WGS84 degrees."""
    xi = (np.asarray(y, dtype=np.float64) - (FALSE_NORTHING_SOUTH if south else 0.0)) / (K0 * _A_RECT)
    eta = (np.asarray(x, dtype=np.float64) - FALSE_EASTING) / (K0 * _A_RECT)
    xi_p, eta_p = xi.copy(), eta.copy()
    for j, b in enumerate(_BETA, start=1):
        xi_p -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta_p -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    tau_p = np.sin(xi_p) / np.sqrt(np.sinh(eta_p) ** 2 + np.cos(xi_p) ** 2)
    lam = np.arctan2(np.sinh(eta_p), np.cos(xi_p))
    # Newton iteration for tau = tan(phi) from tau' (Karney 2011, eqs. 19-21)
    tau = tau_p.copy()
    for _ in range(6):
        sigma = np.sinh(_E * np.arctanh(_E * tau / np.sqrt(1.0 + tau * tau)))
        tp = tau * np.sqrt(1.0 + sigma * sigma) - sigma * np.sqrt(1.0 + tau * tau)
        dtau = ((tau_p - tp) / np.sqrt(1.0 + tp * tp)
                * (1.0 + (1.0 - _E2) * tau * tau) / ((1.0 - _E2) * np.sqrt(1.0 + tau * tau)))
        tau = tau + dtau
    lat = np.degrees(np.arctan(tau))
    lon = np.degrees(lam) + central_meridian(zone)
    return lon, lat
