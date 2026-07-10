from datetime import date
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from insightpipe.models import ModelEvaluation


class ModelEvaluationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert(
        self,
        *,
        subsystem: str,
        model_version: int,
        target_date: date,
        mae: Decimal,
        mape: Decimal,
        baseline_mae: Decimal,
        is_drift: bool,
    ) -> None:
        """Insert one evaluation row, replacing any for the same (subsystem, target_date)."""
        stmt = insert(ModelEvaluation).values(
            subsystem=subsystem,
            model_version=model_version,
            target_date=target_date,
            mae=mae,
            mape=mape,
            baseline_mae=baseline_mae,
            is_drift=is_drift,
        )
        stmt = stmt.on_conflict_do_update(
            constraint="uq_eval_subsystem_date",
            set_={
                "model_version": stmt.excluded.model_version,
                "mae": stmt.excluded.mae,
                "mape": stmt.excluded.mape,
                "baseline_mae": stmt.excluded.baseline_mae,
                "is_drift": stmt.excluded.is_drift,
            },
        )
        await self._session.execute(stmt)

    async def latest(self, subsystem: str) -> ModelEvaluation | None:
        stmt = (
            select(ModelEvaluation)
            .where(ModelEvaluation.subsystem == subsystem)
            .order_by(ModelEvaluation.target_date.desc())
            .limit(1)
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_recent(self, subsystem: str, *, limit: int = 30) -> list[ModelEvaluation]:
        stmt = (
            select(ModelEvaluation)
            .where(ModelEvaluation.subsystem == subsystem)
            .order_by(ModelEvaluation.target_date.desc())
            .limit(limit)
        )
        return list((await self._session.execute(stmt)).scalars().all())
