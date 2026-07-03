from collections.abc import Sequence
from datetime import datetime
from typing import Any, cast

from sqlalchemy import CursorResult, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from insightpipe.ingestion.parser import LoadRecord
from insightpipe.models import LoadMeasurement

# asyncpg caps a statement at 32767 bind parameters; 3 params per row.
_CHUNK_SIZE = 5000


class LoadMeasurementRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_many(self, records: Sequence[LoadRecord]) -> int:
        """Insert records, updating load on (subsystem, measured_at) conflict."""
        total = 0
        for start in range(0, len(records), _CHUNK_SIZE):
            total += await self._upsert_chunk(records[start : start + _CHUNK_SIZE])
        return total

    async def _upsert_chunk(self, records: Sequence[LoadRecord]) -> int:
        stmt = insert(LoadMeasurement).values(
            [
                {
                    "subsystem": r.subsystem,
                    "measured_at": r.measured_at,
                    "load_mwmed": r.load_mwmed,
                }
                for r in records
            ]
        )
        stmt = stmt.on_conflict_do_update(
            constraint="uq_subsystem_measured_at",
            set_={"load_mwmed": stmt.excluded.load_mwmed, "ingested_at": func.now()},
        )
        result = cast("CursorResult[Any]", await self._session.execute(stmt))
        return int(result.rowcount)

    async def latest_measured_at(self) -> dict[str, datetime]:
        """Most recent measurement timestamp per subsystem (data freshness)."""
        stmt = select(
            LoadMeasurement.subsystem,
            func.max(LoadMeasurement.measured_at),
        ).group_by(LoadMeasurement.subsystem)
        rows = (await self._session.execute(stmt)).all()
        return {subsystem: latest for subsystem, latest in rows}
