"""ModelVersionRepository: versioning + registration, against real Postgres."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.repositories.model_versions import (
    ModelVersionNotFoundError,
    ModelVersionRepository,
)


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


async def test_register_inactive_keeps_previous_active(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await _register(repo)  # v1 active
        await session.commit()
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await repo.register(
            subsystem="SE",
            data_start=datetime(2021, 1, 1, tzinfo=UTC),
            data_end=datetime(2026, 6, 30, tzinfo=UTC),
            test_mae=Decimal("400"),
            test_rmse=Decimal("600"),
            test_mape=Decimal("0.01"),
            baseline_mae=Decimal("900"),
            metrics={},
            artifact_path="models/SE/v0002.joblib",
            artifact_sha256="b" * 64,
            activate=False,
        )
        await session.commit()

    async with session_factory() as session:
        active = await ModelVersionRepository(session).latest_active("SE")
    assert active is not None and active.version == 1  # v2 did NOT take over


async def test_promote_switches_active_version(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await _register(repo)  # v1 active
        await _register(repo)  # v2 active (default activate=True)
        await session.commit()

    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        promoted = await repo.promote("SE", 1)
        await session.commit()
        assert promoted.version == 1

    async with session_factory() as session:
        active = await ModelVersionRepository(session).latest_active("SE")
    assert active is not None and active.version == 1


async def test_promote_is_idempotent_for_active_version(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await _register(repo)  # v1
        await _register(repo)  # v2 active
        await session.commit()

    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        promoted = await repo.promote("SE", 2)  # already active
        await session.commit()
        assert promoted.is_active is True

    async with session_factory() as session:
        versions = await ModelVersionRepository(session).list_versions("SE")
    # DB state stable: only v2 active, v1 untouched
    assert [(v.version, v.is_active) for v in versions] == [(2, True), (1, False)]


async def test_promote_unknown_version_raises(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        with pytest.raises(ModelVersionNotFoundError, match="SE v99"):
            await ModelVersionRepository(session).promote("SE", 99)


async def test_list_versions_filters_and_orders_desc(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await _register(repo)
        await _register(repo)
        await _register(repo, subsystem="N")
        await session.commit()

    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        se_versions = await repo.list_versions("SE")
        all_versions = await repo.list_versions(None)

    assert [v.version for v in se_versions] == [2, 1]
    assert len(all_versions) == 3
