from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class PredictionHistoryRecord(BaseModel):
    """Schema representing a single persisted RUL prediction record."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: int
    machine_id: Optional[str] = None
    engine_id: Optional[int] = None
    predicted_rul_cycles: float = Field(ge=0)
    unit: str = "cycles"
    model_name: str
    model_version: str
    cycle: Optional[int] = None
    feature_snapshot: Optional[dict[str, float]] = None
    created_at: datetime


class PredictionHistoryListResponse(BaseModel):
    """Paginated response schema for prediction history queries."""

    model_config = ConfigDict(extra="forbid")

    items: list[PredictionHistoryRecord]
    total: int = Field(ge=0)
    skip: int = Field(ge=0)
    limit: int = Field(ge=1)
