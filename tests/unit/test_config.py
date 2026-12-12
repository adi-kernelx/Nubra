from __future__ import annotations

from pathlib import Path
import pytest
from pydantic import ValidationError

from planner.config import ConfigError, ModelConfig, ModelsFile, get_api_key, load_models


def test_real_models_yaml_loads() -> None:
    models_file = load_models(Path("config/models.yaml"))
    ids = [m.id for m in models_file.models]
    assert len(ids) == len(set(ids)) >= 6
    assert "gemini-hydrogen" in ids
    assert "groq-gpt-oss-20b" in ids
    assert "openrouter-free" in ids


def test_duplicate_ids_rejected() -> None:
    sample = {
        "models": [
            {
                "id": "dup",
                "api": "openai",
                "base_url": "https://api.example.com/v1",
                "api_key_env": "TEST_KEY",
                "model": "m1",
                "price_per_million_tokens": {"input": 0.1, "output": 0.2},
                "limits": {"requests_per_minute": 10, "tokens_per_minute": 1000},
            },
            {
                "id": "dup",
                "api": "anthropic",
                "base_url": "https://api.example.com/v1",
                "api_key_env": "TEST_KEY",
                "model": "m2",
                "price_per_million_tokens": {"input": 0.1, "output": 0.2},
                "limits": {"requests_per_minute": 10, "tokens_per_minute": 1000},
            },
        ]
    }
    with pytest.raises(ValidationError):
        ModelsFile.model_validate(sample)


def test_invalid_api_rejected() -> None:
    with pytest.raises(ValidationError):
        ModelConfig.model_validate(
            {
                "id": "bad",
                "api": "foo",
                "base_url": "https://api.example.com/v1",
                "api_key_env": "TEST_KEY",
                "model": "m1",
                "price_per_million_tokens": {"input": 0.1, "output": 0.2},
                "limits": {"requests_per_minute": 10, "tokens_per_minute": 1000},
            }
        )


def test_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NON_EXISTENT_TEST_KEY", raising=False)
    cfg = ModelConfig.model_validate(
        {
            "id": "m1",
            "api": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key_env": "NON_EXISTENT_TEST_KEY",
            "model": "m1",
            "price_per_million_tokens": {"input": 0.1, "output": 0.2},
            "limits": {"requests_per_minute": 10, "tokens_per_minute": 1000},
        }
    )
    with pytest.raises(ConfigError) as exc_info:
        get_api_key(cfg)
    assert "NON_EXISTENT_TEST_KEY" in str(exc_info.value)


def test_empty_env_values_fall_back_to_defaults(monkeypatch) -> None:
    from datetime import date

    from planner.config import Settings

    monkeypatch.setenv("AS_OF_DATE", "")
    assert Settings().AS_OF_DATE == date.today()
