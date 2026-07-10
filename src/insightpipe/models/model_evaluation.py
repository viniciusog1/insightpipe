from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import Boolean, Date, DateTime, Integer, Numeric, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from insightpipe.models.base import Base


class ModelEvaluation(Base):
    """Daily realized-error backtest of the active model against actual load."""

    __tablename__ = "model_evaluations"
    __table_args__ = (UniqueConstraint("subsystem", "target_date", name="uq_eval_subsystem_date"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    subsystem: Mapped[str] = mapped_column(String(4))
    model_version: Mapped[int] = mapped_column(Integer)
    target_date: Mapped[date] = mapped_column(Date)
    mae: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    mape: Mapped[Decimal] = mapped_column(Numeric(8, 5))
    baseline_mae: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    is_drift: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
