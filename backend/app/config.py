"""Application settings, read from environment variables or backend/.env.

Every field here appears in .env.example (a test enforces this). The env var
name is the field name in upper case, e.g. max_text_length -> MAX_TEXT_LENGTH.
"""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Comma-separated in the environment: "http://a.com,http://b.com".
    # NoDecode stops pydantic-settings from expecting a JSON list.
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["http://localhost:5173"])
    model_device: Literal["auto", "cpu", "cuda"] = "auto"
    max_text_length: int = Field(default=1000, ge=1, le=100_000)

    cache_max_entries: int = Field(default=500, ge=0)  # 0 disables caching
    cache_ttl_seconds: float = Field(default=3600, gt=0)

    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=30, ge=1)
    rate_limit_window_seconds: float = Field(default=60, gt=0)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_comma_separated(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
