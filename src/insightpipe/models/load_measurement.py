from datetime import datetime
from decimal import Decimal

from sqlalchemy import DateTime, Numeric, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from insightpipe.models.base import Base


class LoadMeasurement(Base):
    """Hourly verified load (MWmed) for one subsystem, as published by ONS."""

    __tablename__ = "load_measurements"
    __table_args__ = (
        UniqueConstraint("subsystem", "measured_at", name="uq_subsystem_measured_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    subsystem: Mapped[str] = mapped_column(String(4))
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    load_mwmed: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
