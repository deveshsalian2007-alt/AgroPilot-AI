"""Shape of the JSON the frontend sends to POST /api/analyze.

Pydantic checks types automatically. If the frontend sends a wrong type or an
unsupported crop, FastAPI rejects it BEFORE our code runs (HTTP 422).
"""
from datetime import date
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class GeoJSONPolygon(BaseModel):
    type: Literal["Polygon"]
    # GeoJSON order is [longitude, latitude]. List of rings; ring = list of points.
    coordinates: List[List[List[float]]]


class AnalysisPeriod(BaseModel):
    start: date   # accepts "YYYY-MM-DD"
    end: date

    @model_validator(mode="after")
    def end_not_before_start(self):
        if self.end < self.start:
            raise ValueError("analysis_period.end must not be before start")
        return self


class AnalyzeRequest(BaseModel):
    # Only letters, digits, _ and - : keeps IDs safe to store and log.
    field_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    crop: Literal["paddy"]                 # MVP supports paddy only
    language: Literal["en", "ta"] = "en"
    geometry: GeoJSONPolygon
    analysis_period: Optional[AnalysisPeriod] = None
