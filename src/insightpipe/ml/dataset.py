"""Load one subsystem's hourly series from Postgres into a pandas DataFrame."""

from datetime import datetime

import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.models import LoadMeasurement

MAX_INTERPOLATED_GAP_HOURS = 3


async def load_series(
    session_factory: async_sessionmaker[AsyncSession],
    subsystem: str,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Hourly UTC-indexed frame with one float column `load_mwmed`.

    Full hourly grid; gaps of up to 3h linearly interpolated, longer gaps kept NaN.
    """
    stmt = (
        select(LoadMeasurement.measured_at, LoadMeasurement.load_mwmed)
        .where(LoadMeasurement.subsystem == subsystem)
        .order_by(LoadMeasurement.measured_at)
    )
    if start is not None:
        stmt = stmt.where(LoadMeasurement.measured_at >= start)
    if end is not None:
        stmt = stmt.where(LoadMeasurement.measured_at <= end)

    async with session_factory() as session:
        rows = (await session.execute(stmt)).all()

    df = pd.DataFrame(rows, columns=["measured_at", "load_mwmed"])
    df["load_mwmed"] = df["load_mwmed"].astype("float64")
    df = df.set_index(pd.DatetimeIndex(df["measured_at"], tz="UTC")).drop(columns=["measured_at"])
    if df.empty:
        return df

    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    df = df.reindex(full_index)

    na_run = df["load_mwmed"].isna()
    run_id = (na_run != na_run.shift()).cumsum()
    run_len = na_run.groupby(run_id).transform("sum")
    interpolated = df.interpolate(method="linear", limit_area="inside")
    interpolated.loc[na_run & (run_len > MAX_INTERPOLATED_GAP_HOURS), "load_mwmed"] = float("nan")
    return interpolated
