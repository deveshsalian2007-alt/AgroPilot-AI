"""Exception types raised by the geospatial engine."""


class GeoEngineError(Exception):
    """Base class for geospatial engine errors."""


class RequestError(GeoEngineError, ValueError):
    """The analysis request is invalid (maps to HTTP 400)."""


class GeometryError(RequestError):
    """The field polygon is invalid (maps to HTTP 400)."""


class DataSourceError(GeoEngineError):
    """A satellite catalogue or raster could not be reached or read."""
