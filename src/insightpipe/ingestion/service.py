"""Orchestrates one ingestion: download -> parse -> upsert, with run auditing.

The run record lives in its own transactions so a failed ingestion still
leaves a FAILED audit row behind.
"""

import io
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.core.db import session_scope
from insightpipe.ingestion.client import ONSClient
from insightpipe.ingestion.parser import parse_curva_carga
from insightpipe.models import IngestionTrigger
from insightpipe.repositories.ingestion_runs import IngestionRunRepository
from insightpipe.repositories.load_measurements import LoadMeasurementRepository

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(
        self,
        client: ONSClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._client = client
        self._session_factory = session_factory

    async def ingest_year(self, year: int, *, trigger: IngestionTrigger) -> int:
        """Ingest one year of hourly load data. Returns rows upserted."""
        async with session_scope(self._session_factory) as session:
            run = await IngestionRunRepository(session).start(trigger)
            run_id = run.id

        try:
            csv_text = await self._client.download_year_csv(year)
            result = parse_curva_carga(io.StringIO(csv_text))
            if result.skipped:
                logger.warning("year %d: skipped %d malformed rows", year, result.skipped)

            async with session_scope(self._session_factory) as session:
                upserted = await LoadMeasurementRepository(session).upsert_many(result.records)
        except Exception as exc:
            async with session_scope(self._session_factory) as session:
                await IngestionRunRepository(session).finish_failure(run_id, error=repr(exc))
            raise

        timestamps = [r.measured_at for r in result.records]
        async with session_scope(self._session_factory) as session:
            await IngestionRunRepository(session).finish_success(
                run_id,
                rows_upserted=upserted,
                period_start=min(timestamps, default=None),
                period_end=max(timestamps, default=None),
            )
        logger.info("year %d: upserted %d rows", year, upserted)
        return upserted
