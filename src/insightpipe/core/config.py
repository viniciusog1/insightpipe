from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INSIGHTPIPE_", env_file=".env")

    database_url: str = "postgresql+asyncpg://insightpipe:insightpipe@localhost:5432/insightpipe"
    redis_url: str = "redis://localhost:6379/0"
    promotion_tolerance: float = 0.10  # candidate may regress up to 10% vs active MAE
    drift_factor: float = 1.5  # realized MAE > factor * test_mae => drift


@lru_cache
def get_settings() -> Settings:
    return Settings()
