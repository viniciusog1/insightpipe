"""ModelVersionRepository: versioning + registration, against real Postgres."""

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.repositories.model_versions import ModelVersionRepository


async def _register(repo: ModelVersionRepository, subsystem: str = "SE") -> None:
    await repo.register(
        subsystem=subsystem,
        data_start=datetime(2021, 1, 1, tzinfo=UTC),
        data_end=datetime(2026, 6, 30, tzinfo=UTC),
        test_mae=Decimal("500.1"),
        test_rmse=Decimal("700.2"),
        test_mape=Decimal("0.015"),
        baseline_mae=Decimal("900.9"),
        metrics={"mae_per_horizon": [500.0] * 24},
        artifact_path="models/SE/v0001.joblib",
        artifact_sha256="a" * 64,
    )


async def test_next_version_starts_at_1_and_increments(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        assert await repo.next_version("SE") == 1
        await _register(repo)
        await session.commit()

    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        assert await repo.next_version("SE") == 2
        assert await repo.next_version("N") == 1  # independent per subsystem


async def test_register_activates_new_and_deactivates_previous(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await _register(repo)
        await session.commit()
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await _register(repo)
        await session.commit()

    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        active = await repo.latest_active("SE")
        assert active is not None
        assert active.version == 2
        assert active.is_active is True


async def test_latest_active_none_when_no_models(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        assert await ModelVersionRepository(session).latest_active("SE") is None
