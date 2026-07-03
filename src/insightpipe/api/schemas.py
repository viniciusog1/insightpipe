from datetime import datetime

from pydantic import BaseModel, ConfigDict

from insightpipe.models import IngestionStatus, IngestionTrigger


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
