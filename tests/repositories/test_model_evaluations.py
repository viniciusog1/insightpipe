"""ModelEvaluationRepository: upsert by (subsystem, target_date) + latest."""

from datetime import date
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.repositories.model_evaluations import ModelEvaluationRepository


async def _upsert(
    repo: ModelEvaluationRepository, *, mae: str = "500.0", drift: bool = False
) -> None:
    await repo.upsert(
        subsystem="SE",
        model_version=1,
        target_date=date(2026, 7, 8),
        mae=Decimal(mae),
        mape=Decimal("0.02"),
        baseline_mae=Decimal("900"),
        is_drift=drift,
    )


async def test_upsert_inserts_then_updates(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelEvaluationRepository(session)
        await _upsert(repo)
        await session.commit()
    async with session_factory() as session:
        repo = ModelEvaluationRepository(session)
        await _upsert(repo, mae="450.0", drift=True)  # revised data, same day
        await session.commit()

    async with session_factory() as session:
        repo = ModelEvaluationRepository(session)
        rows = await repo.list_recent("SE", limit=10)

    assert len(rows) == 1
    assert rows[0].mae == Decimal("450.000")
    assert rows[0].is_drift is True


async def test_latest_returns_most_recent_target_date(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelEvaluationRepository(session)
        await repo.upsert(
            subsystem="SE",
            model_version=1,
            target_date=date(2026, 7, 7),
            mae=Decimal("500"),
            mape=Decimal("0.02"),
            baseline_mae=Decimal("900"),
            is_drift=False,
        )
        await _upsert(repo)  # 2026-07-08
        await session.commit()

    async with session_factory() as session:
        latest = await ModelEvaluationRepository(session).latest("SE")

    assert latest is not None and latest.target_date == date(2026, 7, 8)


async def test_latest_none_when_empty(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        assert await ModelEvaluationRepository(session).latest("SE") is None


async def test_list_recent_orders_desc_and_limits(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelEvaluationRepository(session)
        for day in (5, 7, 6):
            await repo.upsert(
                subsystem="SE",
                model_version=1,
                target_date=date(2026, 7, day),
                mae=Decimal("500"),
                mape=Decimal("0.02"),
                baseline_mae=Decimal("900"),
                is_drift=False,
            )
        await session.commit()

    async with session_factory() as session:
        rows = await ModelEvaluationRepository(session).list_recent("SE", limit=2)

    assert [r.target_date for r in rows] == [date(2026, 7, 7), date(2026, 7, 6)]
