from __future__ import annotations

from datetime import date
from decimal import Decimal
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


class ConfigError(Exception):
    """Raised when configuration is invalid or a required secret is missing."""


class Price(BaseModel):
    input: Decimal = Field(ge=0)
    output: Decimal = Field(ge=0)


class Limits(BaseModel):
    requests_per_minute: int = Field(gt=0)
    tokens_per_minute: int = Field(gt=0)
    requests_per_day: int | None = Field(default=None, gt=0)
    tokens_per_day: int | None = Field(default=None, gt=0)


class ModelConfig(BaseModel):
    id: str
    api: Literal["openai", "anthropic"]
    base_url: HttpUrl
    api_key_env: str
    model: str
    price_per_million_tokens: Price
    limits: Limits
    supports_json_mode: bool = False
    reasoning_effort: str | None = None
    timeout_s: float = 60.0


class ModelsFile(BaseModel):
    models: list[ModelConfig]

    @model_validator(mode="after")
    def _reject_duplicate_ids(self) -> ModelsFile:
        seen: set[str] = set()
        for entry in self.models:
            if entry.id in seen:
                raise ValueError(f"Duplicate model id: {entry.id}")
            seen.add(entry.id)
        return self


def load_models(path: str | Path) -> ModelsFile:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ModelsFile.model_validate(raw)


def get_api_key(cfg: ModelConfig) -> str:
    value = os.environ.get(cfg.api_key_env)
    if not value:
        raise ConfigError(f"Missing API key environment variable: {cfg.api_key_env}")
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    MODELS_CONFIG: str = "config/models.yaml"
    SELECTED_CONFIG: str = "config/selected.yaml"
    PIPELINE_CONFIG: str = "config/pipeline.yaml"
    TOTAL_BUDGET_USD: Decimal = Decimal("5")
    DEFAULT_MAX_COST_USD: Decimal = Decimal("0.05")
    AS_OF_DATE: date = Field(default_factory=date.today)
    REQUEST_TIMEOUT_S: float = 90.0
    MAX_IN_FLIGHT: int | None = None
