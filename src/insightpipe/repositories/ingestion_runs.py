from datetime import datetime

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from insightpipe.models import IngestionRun, IngestionStatus, IngestionTrigger


class IngestionRunRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def start(self, trigger: IngestionTrigger) -> IngestionRun:
        run = IngestionRun(status=IngestionStatus.RUNNING, trigger=trigger)
        self._session.add(run)
        await self._session.flush()
        return run

    async def finish_success(
        self,
        run_id: int,
        *,
        rows_upserted: int,
        period_start: datetime | None = None,
        period_end: datetime | None = None,
    ) -> None:
        await self._session.execute(
            update(IngestionRun)
            .where(IngestionRun.id == run_id)
            .values(
                status=IngestionStatus.SUCCESS,
                finished_at=func.now(),
                rows_upserted=rows_upserted,
                period_start=period_start,
                period_end=period_end,
            )
        )

    async def finish_failure(self, run_id: int, *, error: str) -> None:
        await self._session.execute(
            update(IngestionRun)
            .where(IngestionRun.id == run_id)
            .values(status=IngestionStatus.FAILED, finished_at=func.now(), error=error)
        )

    async def list_recent(self, *, limit: int = 20) -> list[IngestionRun]:
        stmt = select(IngestionRun).order_by(IngestionRun.id.desc()).limit(limit)
        return list((await self._session.execute(stmt)).scalars().all())
