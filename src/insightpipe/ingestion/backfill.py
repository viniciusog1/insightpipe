"""One-shot historical backfill: `python -m insightpipe.ingestion.backfill --from-year 2021`."""

import argparse
import asyncio
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from insightpipe.core.db import create_engine, create_session_factory
from insightpipe.ingestion.client import ONSClient
from insightpipe.ingestion.service import IngestionService
from insightpipe.models import IngestionTrigger

logger = logging.getLogger(__name__)


@dataclass
class BackfillSummary:
    years_ok: list[int] = field(default_factory=list)
    years_failed: list[int] = field(default_factory=list)
    rows_upserted: int = 0


async def run_backfill(
    service: IngestionService, *, from_year: int, to_year: int
) -> BackfillSummary:
    summary = BackfillSummary()
    for year in range(from_year, to_year + 1):
        try:
            summary.rows_upserted += await service.ingest_year(
                year, trigger=IngestionTrigger.BACKFILL
            )
            summary.years_ok.append(year)
        except Exception:
            logger.exception("backfill failed for year %d, continuing", year)
            summary.years_failed.append(year)
    return summary


async def _main(from_year: int, to_year: int) -> BackfillSummary:
    engine = create_engine()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as http:
            service = IngestionService(
                client=ONSClient(http),
                session_factory=create_session_factory(engine),
            )
            return await run_backfill(service, from_year=from_year, to_year=to_year)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Backfill historical ONS load data")
    parser.add_argument("--from-year", type=int, default=2021)
    parser.add_argument("--to-year", type=int, default=datetime.now(UTC).year)
    args = parser.parse_args()

    result = asyncio.run(_main(args.from_year, args.to_year))
    print(
        f"backfill done: ok={result.years_ok} failed={result.years_failed} "
        f"rows={result.rows_upserted}"
    )
    raise SystemExit(1 if result.years_failed else 0)
