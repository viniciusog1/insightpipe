from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from insightpipe.models import IngestionStatus, IngestionTrigger

Subsystem = Literal["N", "NE", "S", "SE"]


class HealthResponse(BaseModel):
    status: str
    database: bool


class IngestionRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    started_at: datetime
    finished_at: datetime | None
    status: IngestionStatus
    trigger: IngestionTrigger
    period_start: datetime | None
    period_end: datetime | None
    rows_upserted: int
    error: str | None


class IngestionStatusResponse(BaseModel):
    last_run: IngestionRunOut | None
    freshness: dict[str, datetime]


class PredictRequest(BaseModel):
    subsystem: Subsystem


class PredictionPoint(BaseModel):
    timestamp: datetime
    load_mwmed: float


class PredictResponse(BaseModel):
    subsystem: str
    model_version: int
    base_time: datetime
    data_lag_hours: int
    generated_at: datetime
    cached: bool
    predictions: list[PredictionPoint]


class ModelVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    subsystem: str
    version: int
    trained_at: datetime
    data_start: datetime
    data_end: datetime
    test_mae: Decimal
    test_rmse: Decimal
    test_mape: Decimal
    baseline_mae: Decimal
    is_active: bool
