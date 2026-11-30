"""GeoTIFF georeferencing I/O for inference outputs (tifffile only, no GDAL).

Design rules:
- Georeferencing is read from the source GeoTIFF's own tags and copied verbatim to
  outputs, so predictions share exactly the source CRS, transform and dimensions.
- If a source has no georeferencing, ``read_georeference`` returns ``None``. Callers
  must then write non-georeferenced outputs; no CRS or transform is ever invented.
- Only north-up grids are supported (no rotation/shear). Anything else raises.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile

from dataset import load_s1_chw

TAG_PIXEL_SCALE = 33550
TAG_TIEPOINT = 33922
TAG_TRANSFORMATION = 34264
TAG_GEOKEYS = 34735
TAG_GEO_DOUBLES = 34736
TAG_GEO_ASCII = 34737
TAG_GDAL_METADATA = 42112
TAG_GDAL_NODATA = 42113
GEO_TAG_DTYPES = {TAG_PIXEL_SCALE: "d", TAG_TIEPOINT: "d", TAG_TRANSFORMATION: "d",
                  TAG_GEOKEYS: "H", TAG_GEO_DOUBLES: "d", TAG_GEO_ASCII: "s"}

KEY_RASTER_TYPE = 1025           # 1 = PixelIsArea, 2 = PixelIsPoint
KEY_GEOGRAPHIC_TYPE = 2048
KEY_PROJECTED_CS_TYPE = 3072


@dataclass(frozen=True)
class GeoReference:
    """North-up raster georeference taken from a source GeoTIFF.

    ``transform`` follows the affine convention x = a*col + b*row + c,
    y = d*col + e*row + f for the *upper-left corner* of pixel (row, col).
    """

    shape: tuple[int, int]
    epsg: Optional[int]
    transform: tuple[float, float, float, float, float, float]
    raster_type: str                  # "area" or "point" (as declared by the source)
    geo_tags: tuple                   # raw (code, dtype, value) tuples to copy verbatim
    source_path: str

    @property
    def pixel_size(self) -> tuple[float, float]:
        return (self.transform[0], -self.transform[4])

    @property
    def is_geographic(self) -> bool:
        return self.epsg == 4326

    def bounds(self) -> tuple[float, float, float, float]:
        a, _, c, _, e, f = self.transform
        h, w = self.shape
        return (c, f + e * h, c + a * w, f)

    def aligned_with(self, other: "GeoReference", tol_pixels: float = 1e-3) -> bool:
        """Same CRS and shape, and every pixel corner within ``tol_pixels`` of the other grid."""
        if other is None or self.epsg != other.epsg or self.shape != other.shape:
            return False
        h, w = self.shape
        a, _, c, _, e, f = self.transform
        a2, _, c2, _, e2, f2 = other.transform
        dx = max(abs(c - c2), abs((c + a * w) - (c2 + a2 * w)))
        dy = max(abs(f - f2), abs((f + e * h) - (f2 + e2 * h)))
        return dx <= tol_pixels * abs(a) and dy <= tol_pixels * abs(e)

    def window(self, row0: int, col0: int, height: int, width: int) -> "GeoReference":
        """Georeference of the sub-grid starting at (row0, col0); same CRS and pixel size.

        The tiepoint / transformation tags are rewritten for the new origin; all other
        geo tags (GeoKeys, ASCII/double params) are copied unchanged.
        """
        h, w = self.shape
        if not (0 <= row0 and 0 <= col0 and height >= 1 and width >= 1
                and row0 + height <= h and col0 + width <= w):
            raise ValueError(f"window {(row0, col0, height, width)} outside raster {self.shape}")
        a, b, c, d, e, f = self.transform
        c2, f2 = c + a * col0, f + e * row0
        tags = []
        for code, dtype, value in self.geo_tags:
            if code == TAG_TIEPOINT:
                tx, ty = (c2 + a / 2.0, f2 + e / 2.0) if self.raster_type == "point" else (c2, f2)
                value = (0.0, 0.0, 0.0, tx, ty, 0.0)
            elif code == TAG_TRANSFORMATION:
                m = list(value)
                tx, ty = (c2 + a / 2.0, f2 + e / 2.0) if self.raster_type == "point" else (c2, f2)
                m[3], m[7] = tx, ty
                value = tuple(m)
            tags.append((code, dtype, value))
        return GeoReference(shape=(int(height), int(width)), epsg=self.epsg, transform=(a, b, c2, d, e, f2),
                            raster_type=self.raster_type, geo_tags=tuple(tags), source_path=self.source_path)

    def to_dict(self) -> dict:
        return {"shape": list(self.shape), "epsg": self.epsg, "crs": f"EPSG:{self.epsg}" if self.epsg else None,
                "transform": list(self.transform), "pixel_size": list(self.pixel_size),
                "raster_type": self.raster_type, "bounds": list(self.bounds()),
                "source_path": self.source_path.replace("\\", "/")}


def _geokeys(keys: tuple) -> dict[int, int]:
    out = {}
    for i in range(4, len(keys) - 3, 4):
        if keys[i + 1] == 0:  # value stored inline
            out[int(keys[i])] = int(keys[i + 3])
    return out


def read_georeference(path: str | Path) -> Optional[GeoReference]:
    """Return the GeoReference of a GeoTIFF, or None if it has no georeferencing tags."""
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        tags = page.tags
        shape = (int(page.imagelength), int(page.imagewidth))
        has_scale_tie = TAG_PIXEL_SCALE in tags and TAG_TIEPOINT in tags
        if not has_scale_tie and TAG_TRANSFORMATION not in tags:
            return None
        keys = _geokeys(tuple(tags[TAG_GEOKEYS].value)) if TAG_GEOKEYS in tags else {}
        epsg = keys.get(KEY_PROJECTED_CS_TYPE) or keys.get(KEY_GEOGRAPHIC_TYPE)
        if epsg in (None, 32767):  # 32767 = user-defined; not resolvable without GDAL/PROJ
            epsg = None
        raster_type = "point" if keys.get(KEY_RASTER_TYPE) == 2 else "area"

        if has_scale_tie:
            sx, sy = (float(v) for v in tags[TAG_PIXEL_SCALE].value[:2])
            tie = [float(v) for v in tags[TAG_TIEPOINT].value]
            if len(tie) > 6:
                raise ValueError(f"{path}: multiple tiepoints (warped grid) are not supported")
            i, j, _, x, y, _ = tie
            c, f = x - i * sx, y + j * sy
            a, b, d, e = sx, 0.0, 0.0, -sy
        else:
            m = [float(v) for v in tags[TAG_TRANSFORMATION].value]
            a, b, c, d, e, f = m[0], m[1], m[3], m[4], m[5], m[7]
            if abs(b) > 0 or abs(d) > 0:
                raise ValueError(f"{path}: rotated/sheared grids are not supported")
        if raster_type == "point":  # tiepoint refers to pixel centre -> shift to corner (GDAL convention)
            c, f = c - a / 2.0, f - e / 2.0
        if not (a > 0 and e < 0):
            raise ValueError(f"{path}: only north-up grids with positive pixel width are supported")

        geo_tags = tuple((code, GEO_TAG_DTYPES[code], tags[code].value)
                         for code in GEO_TAG_DTYPES if code in tags)
    return GeoReference(shape=shape, epsg=epsg, transform=(a, b, c, d, e, f),
                        raster_type=raster_type, geo_tags=geo_tags, source_path=str(path))


TIFF_COMPRESSION_LZW = 5


def lzw_decode(data: bytes) -> bytes:
    """Decode one TIFF LZW-compressed strip/tile (TIFF 6.0 section 13, MSB-first, early change).

    Pure Python, no imagecodecs. Lossless by definition: the decoded bytes are exactly the
    bytes the encoder was given. Raises ValueError on a corrupt stream.
    """
    src = bytes(data) + b"\x00\x00\x00"
    total_bits = len(data) * 8
    table: list[bytes] = [bytes([i]) for i in range(256)] + [b"", b""]
    out = bytearray()
    bitpos, nbits, prev = 0, 9, None
    while bitpos + nbits <= total_bits:
        p = bitpos >> 3
        word = (src[p] << 16) | (src[p + 1] << 8) | src[p + 2]
        code = (word >> (24 - (bitpos & 7) - nbits)) & ((1 << nbits) - 1)
        bitpos += nbits
        if code == 257:  # EndOfInformation
            break
        if code == 256:  # ClearCode
            del table[258:]
            nbits, prev = 9, None
            continue
        if prev is None:
            if code >= 256:
                raise ValueError(f"corrupt LZW stream: first code after clear is {code}")
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            table.append(prev + entry[:1])
        elif code == len(table):
            entry = prev + prev[:1]
            table.append(entry)
        else:
            raise ValueError(f"corrupt LZW stream: code {code} > table size {len(table)}")
        out += entry
        prev = entry
        if len(table) + 1 >= (1 << nbits) and nbits < 12:  # TIFF "early change"
            nbits += 1
    return bytes(out)


def read_lzw_single_band(path: str | Path) -> np.ndarray:
    """Read a single-band, LZW-compressed (predictor 1) TIFF without imagecodecs.

    Supports tiled and stripped layouts, any numeric dtype and either byte order. Anything
    else (predictors, multi-sample pixels, multiple pages) raises ValueError.
    """
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        if int(page.compression) != TIFF_COMPRESSION_LZW:
            raise ValueError(f"{path}: not LZW-compressed")
        if int(page.predictor) != 1:
            raise ValueError(f"{path}: LZW with predictor {int(page.predictor)} is not supported by the built-in "
                             "decoder")
        if page.samplesperpixel != 1 or int(getattr(page, "fillorder", 1)) != 1:
            raise ValueError(f"{path}: only single-sample pixels with fill order 1 are supported")
        h, w = int(page.imagelength), int(page.imagewidth)
        dtype = np.dtype(page.dtype).newbyteorder(tif.byteorder)
        if page.is_tiled:
            th, tw = int(page.tilelength), int(page.tilewidth)
        else:
            th, tw = int(page.rowsperstrip) if page.rowsperstrip else h, w
            th = min(th, h)
        offsets, counts = page.dataoffsets, page.databytecounts
        n_down, n_across = -(-h // th), -(-w // tw)
        if len(offsets) != n_down * n_across:
            raise ValueError(f"{path}: {len(offsets)} chunks, expected {n_down * n_across}")
        out = np.empty((n_down * th, n_across * tw), dtype=dtype.newbyteorder("="))
        fh = tif.filehandle
        for idx, (off, cnt) in enumerate(zip(offsets, counts)):
            r, c = divmod(idx, n_across)
            rows = th if page.is_tiled else min(th, h - r * th)
            fh.seek(off)
            raw = lzw_decode(fh.read(cnt))
            need = rows * tw * dtype.itemsize
            if len(raw) < need:
                raise ValueError(f"{path}: chunk {idx} decoded to {len(raw)} bytes, expected {need}")
            block = np.frombuffer(raw[:need], dtype=dtype).reshape(rows, tw)
            out[r * th:r * th + rows, c * tw:(c + 1) * tw] = block
    return out[:h, :w]


def read_gdal_nodata(path: str | Path) -> Optional[float]:
    """Return the declared GDAL_NODATA value (may be NaN), or None if not declared."""
    with tifffile.TiffFile(str(path)) as tif:
        tags = tif.pages[0].tags
        if TAG_GDAL_NODATA not in tags:
            return None
        raw = str(tags[TAG_GDAL_NODATA].value).strip().strip("\x00")
    try:
        return float(raw)
    except ValueError:
        return None


def read_band_descriptions(path: str | Path) -> list[str]:
    """Band descriptions from GDAL_METADATA (empty list if absent)."""
    with tifffile.TiffFile(str(path)) as tif:
        tags = tif.pages[0].tags
        if TAG_GDAL_METADATA not in tags:
            return []
        xml = str(tags[TAG_GDAL_METADATA].value)
    found = re.findall(r'<Item name="DESCRIPTION" sample="(\d+)" role="description">([^<]*)</Item>', xml)
    return [name for _, name in sorted(found, key=lambda t: int(t[0]))]


def read_s1_geotiff(path: str | Path) -> tuple[np.ndarray, Optional[GeoReference], list[str]]:
    """Load a Sentinel-1 VV/VH GeoTIFF in the Sen1Floods11 format.

    Returns ``(s1_chw float32 (2,H,W) in dB, georeference or None, warnings)``.
    A declared numeric GDAL_NODATA value is converted to NaN so it is masked downstream.
    """
    warnings: list[str] = []
    s1 = load_s1_chw(Path(path))
    descriptions = read_band_descriptions(path)
    if descriptions:
        if [d.upper() for d in descriptions[:2]] != ["VV", "VH"]:
            raise ValueError(f"{path}: expected band order ['VV', 'VH'], found {descriptions}")
    else:
        warnings.append("Band descriptions absent; assumed band order VV, VH.")
    nodata = read_gdal_nodata(path)
    if nodata is not None and not math.isnan(nodata):
        s1 = np.where(s1 == np.float32(nodata), np.nan, s1).astype(np.float32)
    georef = read_georeference(path)
    if georef is None:
        warnings.append("Source has no georeferencing; outputs are not georeferenced.")
    elif georef.shape != tuple(s1.shape[1:]):
        raise ValueError(f"{path}: georeference shape {georef.shape} != data shape {s1.shape[1:]}")
    return s1, georef, warnings


def write_raster(path: str | Path, array: np.ndarray, georef: Optional[GeoReference],
                 nodata: Optional[float] = None, description: Optional[str] = None) -> bool:
    """Write a single-band (H, W) raster, copying the source georeferencing when given.

    Returns True if the file is georeferenced. With ``georef=None`` a plain TIFF is
    written (no CRS/transform invented).
    """
    if array.ndim != 2:
        raise ValueError(f"Expected (H, W) array, got {array.shape}")
    extratags = []
    if georef is not None:
        if tuple(array.shape) != georef.shape:
            raise ValueError(f"Array shape {array.shape} != georeference shape {georef.shape}")
        for code, dtype, value in georef.geo_tags:
            if dtype == "s":
                extratags.append((code, "s", 0, str(value), True))
            else:
                vals = tuple(value) if isinstance(value, (tuple, list)) else (value,)
                extratags.append((code, dtype, len(vals), vals, True))
    if nodata is not None:
        extratags.append((TAG_GDAL_NODATA, "s", 0, "nan" if math.isnan(nodata) else repr(nodata), True))
    if description:
        xml = (f'<GDALMetadata><Item name="DESCRIPTION" sample="0" role="description">'
               f"{description}</Item></GDALMetadata>")
        extratags.append((TAG_GDAL_METADATA, "s", 0, xml, True))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), array, photometric="minisblack", compression="zlib",
                     extratags=extratags, metadata=None)
    return georef is not None
