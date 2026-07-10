"""Settings must come from environment variables with the INSIGHTPIPE_ prefix."""

from insightpipe.core.config import Settings


def test_settings_read_from_env(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv(
        "INSIGHTPIPE_DATABASE_URL",
        "postgresql+asyncpg://u:p@somehost:5432/somedb",
    )
    monkeypatch.setenv("INSIGHTPIPE_REDIS_URL", "redis://somehost:6379/3")

    settings = Settings()

    assert settings.database_url == "postgresql+asyncpg://u:p@somehost:5432/somedb"
    assert settings.redis_url == "redis://somehost:6379/3"


def test_settings_have_local_defaults(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("INSIGHTPIPE_DATABASE_URL", raising=False)
    monkeypatch.delenv("INSIGHTPIPE_REDIS_URL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.database_url.startswith("postgresql+asyncpg://")
    assert settings.redis_url.startswith("redis://")


def test_mlops_settings_have_defaults(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("INSIGHTPIPE_PROMOTION_TOLERANCE", raising=False)
    monkeypatch.delenv("INSIGHTPIPE_DRIFT_FACTOR", raising=False)

    settings = Settings(_env_file=None)

    assert settings.promotion_tolerance == 0.10
    assert settings.drift_factor == 1.5
