"""Read any (cloud-optimised) GeoTIFF onto the analysis grid."""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from .errors import DataSourceError
from .geometry import AnalysisGrid
from .stac import redact_url

# Read only the bytes needed from remote COGs; do not list S3/Blob "directories".
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "VSI_CACHE": "TRUE",
    "AWS_NO_SIGN_REQUEST": "YES",
}

RESAMPLING = {"nearest": Resampling.nearest, "bilinear": Resampling.bilinear}


def read_band_on_grid(href: str, grid: AnalysisGrid, nodata: float, resampling: str = "nearest") -> np.ndarray:
    """Return band 1 of ``href`` warped onto ``grid``; pixels outside the source are ``nodata``."""
    try:
        with rasterio.Env(**GDAL_ENV):
            with rasterio.open(href) as src:
                src_nodata = src.nodata if src.nodata is not None else nodata
                with WarpedVRT(
                    src,
                    crs=grid.crs,
                    transform=grid.transform,
                    width=grid.width,
                    height=grid.height,
                    resampling=RESAMPLING[resampling],
                    src_nodata=src_nodata,
                    nodata=nodata,
                ) as vrt:
                    return vrt.read(1)
    except rasterio.errors.RasterioError as exc:
        detail = str(exc).replace(href, redact_url(href))
        if "?" in href:
            detail = detail.replace(href.split("?", 1)[1], "<token>")
        raise DataSourceError(f"Could not read raster {redact_url(href)}: {detail}") from None
