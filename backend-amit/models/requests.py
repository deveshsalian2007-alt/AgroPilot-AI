"""Shape of the JSON the frontend sends to POST /api/analyze.

Pydantic checks types automatically. If the frontend sends a wrong type or an
unsupported crop, FastAPI rejects it BEFORE our code runs (HTTP 422).
"""
import re
from datetime import date, datetime, timezone
from typing import List, Literal, Optional

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

# Analysis-period rules mirror the geospatial engine (geospatial-snehendu/agropilot_geo/
# engine.py::_validate_period and config.GeoConfig.max_period_days), so a bad period
# is a 422 here instead of a failed job later.
MIN_START_DATE = date(2017, 3, 28)   # Sentinel-2 Level-2A coverage starts here
MAX_PERIOD_DAYS = 400                # (end - start).days may be at most this
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def utc_today() -> date:
    """'Today' as the engine sees it (UTC). Tests patch this function."""
    return datetime.now(timezone.utc).date()

# Two request drafts exist (frontend-mehul VITE_REQUEST_STYLE):
#   "blueprint": geometry + analysis_period   (canonical here; original backend v1 names)
#   "contract":  field    + date_range        (docs/architecture/API_CONTRACT.md)
# Both are accepted until the team locks one. Sending both names for the same
# thing is rejected so the backend never has to guess which one was meant.
_ALIAS_PAIRS = (("geometry", "field"), ("analysis_period", "date_range"))


class GeoJSONPolygon(BaseModel):
    type: Literal["Polygon"]
    # GeoJSON order is [longitude, latitude]. List of rings; ring = list of points.
    coordinates: List[List[List[float]]]


class AnalysisPeriod(BaseModel):
    start: date   # "YYYY-MM-DD" only
    end: date

    @field_validator("start", "end", mode="before")
    @classmethod
    def iso_date_only(cls, value, info):
        # Without this, pydantic's lax mode also accepts numbers (0 -> 1970-01-01) and
        # datetime strings, and gives confusing messages for e.g. "20261001".
        name = info.field_name
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        if not isinstance(value, str) or not _ISO_DATE.match(value):
            raise ValueError(f"{name} must be a date in YYYY-MM-DD format, e.g. \"2026-10-01\".")
        try:
            return date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{name} '{value}' is not a real calendar date.") from None

    @model_validator(mode="after")
    def period_rules(self):
        problems = []
        if self.end < self.start:
            problems.append(f"The start date ({self.start}) must be on or before the end date ({self.end}).")
        if self.start < MIN_START_DATE:
            problems.append(f"The start date ({self.start}) is before {MIN_START_DATE}, when Sentinel-2 "
                            "Level-2A coverage begins. Choose a later start date.")
        today = utc_today()
        if self.end > today:
            problems.append(f"The end date ({self.end}) is in the future. The latest allowed end date is "
                            f"today, {today} (UTC).")
        days = (self.end - self.start).days
        if days > MAX_PERIOD_DAYS:
            problems.append(f"The analysis period is {days} days long; the maximum is {MAX_PERIOD_DAYS} days.")
        if problems:
            raise ValueError(" ".join(problems))
        return self


class AnalyzeRequest(BaseModel):
    # Only letters, digits, _ and - : keeps IDs safe to store and log.
    field_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    crop: Literal["paddy"]                 # MVP supports paddy only
    language: Literal["en", "ta"] = "en"
    geometry: GeoJSONPolygon = Field(validation_alias=AliasChoices("geometry", "field"))
    analysis_period: Optional[AnalysisPeriod] = Field(
        default=None, validation_alias=AliasChoices("analysis_period", "date_range"))

    @model_validator(mode="before")
    @classmethod
    def one_name_per_value(cls, data):
        if isinstance(data, dict):
            for canonical, alias in _ALIAS_PAIRS:
                if canonical in data and alias in data:
                    raise ValueError(f"Send either '{canonical}' or '{alias}', not both.")
        return data
