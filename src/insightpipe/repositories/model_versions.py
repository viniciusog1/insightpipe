from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from insightpipe.models import ModelVersion


class ModelVersionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def next_version(self, subsystem: str) -> int:
        stmt = select(func.max(ModelVersion.version)).where(ModelVersion.subsystem == subsystem)
        current = (await self._session.execute(stmt)).scalar_one_or_none()
        return (current or 0) + 1

    async def register(
        self,
        *,
        subsystem: str,
        data_start: datetime,
        data_end: datetime,
        test_mae: Decimal,
        test_rmse: Decimal,
        test_mape: Decimal,
        baseline_mae: Decimal,
        metrics: dict[str, Any],
        artifact_path: str,
        artifact_sha256: str,
    ) -> ModelVersion:
        """Insert a new version as active, deactivating the previous one."""
        await self._session.execute(
            update(ModelVersion)
            .where(ModelVersion.subsystem == subsystem, ModelVersion.is_active)
            .values(is_active=False)
        )
        version = ModelVersion(
            subsystem=subsystem,
            version=await self.next_version(subsystem),
            data_start=data_start,
            data_end=data_end,
            test_mae=test_mae,
            test_rmse=test_rmse,
            test_mape=test_mape,
            baseline_mae=baseline_mae,
            metrics=metrics,
            artifact_path=artifact_path,
            artifact_sha256=artifact_sha256,
            is_active=True,
        )
        self._session.add(version)
        await self._session.flush()
        return version

    async def latest_active(self, subsystem: str) -> ModelVersion | None:
        stmt = select(ModelVersion).where(
            ModelVersion.subsystem == subsystem, ModelVersion.is_active
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()
