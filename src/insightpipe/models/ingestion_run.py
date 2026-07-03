import enum
from datetime import datetime

from sqlalchemy import DateTime, Enum, Integer, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from insightpipe.models.base import Base


class IngestionStatus(enum.StrEnum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


class IngestionTrigger(enum.StrEnum):
    CRON = "cron"
    BACKFILL = "backfill"
    MANUAL = "manual"


class IngestionRun(Base):
    """Audit record for one ingestion execution."""

    __tablename__ = "ingestion_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[IngestionStatus] = mapped_column(
        Enum(IngestionStatus, values_callable=lambda e: [m.value for m in e])
    )
    trigger: Mapped[IngestionTrigger] = mapped_column(
        Enum(IngestionTrigger, values_callable=lambda e: [m.value for m in e])
    )
    period_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rows_upserted: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
