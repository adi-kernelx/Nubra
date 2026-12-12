from __future__ import annotations

from datetime import date
from decimal import Decimal
import os
from pathlib import Path
from typing import Any, Literal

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
    # Sampling temperature sent with each request; null sends none (required by current Claude
    # models and OpenAI reasoning models). Defaults to 0 for `openai` and null for `anthropic`.
    temperature: float | None = None
    # Name of the output-length field for `openai` APIs: OpenAI reasoning models need
    # `max_completion_tokens`; most OpenAI-compatible providers accept `max_tokens`.
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    # Added to each step's max_tokens for this model, for models whose hidden reasoning or
    # thinking counts against the output limit. Included in budget and rate-limit reservations.
    extra_output_tokens: int = Field(default=0, ge=0)
    # Provider-specific fields merged into every request body, e.g. OpenRouter's
    # {"reasoning": {"enabled": false}}. Keys set here override the adapter's own fields.
    extra_body: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _default_temperature(self) -> ModelConfig:
        if "temperature" not in self.model_fields_set and self.api == "openai":
            self.temperature = 0.0
        return self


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
    # Comma-separated model ids; overrides pipeline.yaml eval.judge_chain when set.
    JUDGE_CHAIN: str | None = None


def apply_judge_override(raw_pipeline: dict, judge_chain: str | None) -> dict:
    """Replace eval.judge_chain in a raw pipeline dict with the comma-separated JUDGE_CHAIN value, if set."""
    if judge_chain:
        ids = [m.strip() for m in judge_chain.split(",") if m.strip()]
        if ids:
            raw_pipeline.setdefault("eval", {})["judge_chain"] = ids
    return raw_pipeline
