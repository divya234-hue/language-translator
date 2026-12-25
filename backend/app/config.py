"""Application settings, read from environment variables or backend/.env.

Every field here appears in .env.example (a test enforces this). The env var
name is the field name in upper case, e.g. max_text_length -> MAX_TEXT_LENGTH.
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.services.languages import MODEL_NAMES

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"  # backend/models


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

    # Inference. "ctranslate2" serves the int8 models made by
    # `python -m app.convert_models`; "pytorch" loads the Hugging Face models
    # directly and needs the optional torch dependencies.
    inference_engine: Literal["ctranslate2", "pytorch"] = "ctranslate2"
    models_dir: Path = DEFAULT_MODELS_DIR
    # CPU threads used by one translation (0 = the library's own default), and
    # translations that may run model code at the same time. Defaults chosen
    # from a measured 1/2/4-client benchmark (README, "Serving measurements");
    # 8 threads with more than one concurrent translation was ~10x slower there.
    inference_threads: int = Field(default=4, ge=0, le=256)
    max_concurrent_translations: int = Field(default=2, ge=1, le=64)
    # Models loaded at startup: "none", "all", or model pairs like "en-fr,hi-en".
    preload_models: Annotated[list[str], NoDecode] = Field(default_factory=list)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_comma_separated(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("preload_models", mode="before")
    @classmethod
    def parse_preload(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        text = value.strip().lower()
        if text in ("", "none"):
            return []
        if text == "all":
            return list(MODEL_NAMES)
        pairs = [p.strip() for p in text.split(",") if p.strip()]
        unknown = [p for p in pairs if p not in MODEL_NAMES]
        if unknown:
            raise ValueError(f"unknown model pair(s) {unknown}; choose from {sorted(MODEL_NAMES)}, 'all' or 'none'")
        return list(dict.fromkeys(pairs))


@lru_cache
def get_settings() -> Settings:
    return Settings()
