"""AgroPilot AI geospatial engine (Member 2).

    from agropilot_geo import analyse_field
    result = analyse_field(geometry, "2026-08-01", "2026-11-27", job_id="job-001")
    result.evidence   # payload for agents-devesh run_agent_pipeline()
    result.details    # timeline, scene IDs, map layers, API summary for backend/frontend
"""

from .config import PROCESSING_VERSION as __version__
from .config import GeoConfig
from .engine import GeoAnalysisResult, analyse_field
from .errors import DataSourceError, GeoEngineError, GeometryError, RequestError
from .field_request import analyse_field_request
from .gee_s1 import Sigma0Fetch, fetch_s1_sigma0_pair

__all__ = [
    "analyse_field",
    "analyse_field_request",
    "fetch_s1_sigma0_pair",
    "Sigma0Fetch",
    "GeoAnalysisResult",
    "GeoConfig",
    "GeoEngineError",
    "GeometryError",
    "RequestError",
    "DataSourceError",
    "__version__",
]
