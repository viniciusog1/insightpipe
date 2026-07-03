from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import Boolean, DateTime, Integer, Numeric, String, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from insightpipe.models.base import Base


class ModelVersion(Base):
    """One trained artifact for one subsystem, with its evaluation metrics."""

    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("subsystem", "version", name="uq_subsystem_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    subsystem: Mapped[str] = mapped_column(String(4))
    version: Mapped[int] = mapped_column(Integer)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    data_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    data_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    test_mae: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    test_rmse: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    test_mape: Mapped[Decimal] = mapped_column(Numeric(8, 5))
    baseline_mae: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB)
    artifact_path: Mapped[str] = mapped_column(String(255))
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
