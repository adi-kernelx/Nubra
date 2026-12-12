from __future__ import annotations

import json
import httpx
import pytest
import respx

from planner.config import ModelConfig
from planner.llm.adapters.anthropic_messages import AnthropicMessagesAdapter
from planner.llm.adapters.openai_chat import OpenAIChatAdapter
from planner.llm.registry import ClientPool, build_adapter
from planner.llm.types import (
    Message,
    ProviderClientError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitedError,
)


def _cfg(
    *,
    api: str = "openai",
    base_url: str = "https://api.example.com/v1",
    supports_json_mode: bool = True,
) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "id": "m1",
            "api": api,
            "base_url": base_url,
            "api_key_env": "TEST_LLM_KEY",
            "model": "test-model",
            "price_per_million_tokens": {"input": 0.1, "output": 0.2},
            "limits": {"requests_per_minute": 60, "tokens_per_minute": 100000},
            "supports_json_mode": supports_json_mode,
        }
    )


@pytest.mark.asyncio
async def test_openai_success_and_missing_usage_estimation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret-123")
    cfg = _cfg(supports_json_mode=True)
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.example.com/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": '{"ok": true}'}}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                    },
                ),
                httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "hello world"}}]},
                ),
            ]
        )
        async with httpx.AsyncClient() as client:
            adapter = build_adapter(cfg, client)
            assert isinstance(adapter, OpenAIChatAdapter)
            c1 = await adapter.complete([Message(role="user", content="hi")], 100, True, 10.0)
            assert c1.text == '{"ok": true}'
            assert (c1.input_tokens, c1.output_tokens, c1.usage_estimated) == (12, 5, False)
            assert b'"response_format":{"type":"json_object"}' in route.calls[0].request.content.replace(b" ", b"")

            c2 = await adapter.complete([Message(role="user", content="hi")], 100, True, 10.0)
            assert c2.usage_estimated is True
            assert c2.input_tokens > 0 and c2.output_tokens > 0


@pytest.mark.asyncio
async def test_openai_json_mode_omitted_when_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret-123")
    cfg = _cfg(supports_json_mode=False)
    with respx.mock() as mock:
        route = mock.post("https://api.example.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
            )
        )
        async with httpx.AsyncClient() as client:
            adapter = build_adapter(cfg, client)
            await adapter.complete([Message(role="user", content="hi")], 50, True, 10.0)
            assert b"response_format" not in route.calls[0].request.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resp", "exc_cls", "extra"),
    [
        (httpx.Response(429, headers={"Retry-After": "3"}), RateLimitedError, 3.0),
        (httpx.Response(500, text="boom"), ProviderServerError, 500),
        (httpx.Response(401, text="unauth"), ProviderClientError, 401),
    ],
)
async def test_openai_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    resp: httpx.Response,
    exc_cls: type[Exception],
    extra: float | int,
) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret-123")
    cfg = _cfg()
    with respx.mock() as mock:
        mock.post("https://api.example.com/v1/chat/completions").mock(return_value=resp)
        async with httpx.AsyncClient() as client:
            adapter = build_adapter(cfg, client)
            with pytest.raises(exc_cls) as ei:
                await adapter.complete([Message(role="user", content="hi")], 50, False, 10.0)
            if isinstance(ei.value, RateLimitedError):
                assert ei.value.retry_after_s == extra
            elif isinstance(ei.value, (ProviderServerError, ProviderClientError)):
                assert ei.value.status == extra


@pytest.mark.asyncio
async def test_openai_timeout_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret-123")
    cfg = _cfg()
    with respx.mock() as mock:
        mock.post("https://api.example.com/v1/chat/completions").mock(side_effect=httpx.ReadTimeout("slow"))
        async with httpx.AsyncClient() as client:
            adapter = build_adapter(cfg, client)
            with pytest.raises(ProviderTimeoutError):
                await adapter.complete([Message(role="user", content="hi")], 50, False, 1.0)


@pytest.mark.asyncio
async def test_anthropic_adapter_system_and_529(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "anth-key")
    cfg = _cfg(api="anthropic", base_url="https://api.anthropic.com/v1")
    with respx.mock() as mock:
        route = mock.post("https://api.anthropic.com/v1/messages").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "content": [{"type": "text", "text": "part1 "}, {"type": "text", "text": "part2"}],
                        "usage": {"input_tokens": 20, "output_tokens": 7},
                    },
                ),
                httpx.Response(529, text="overloaded"),
            ]
        )
        pool = ClientPool()
        try:
            adapter = build_adapter(cfg, pool.get(str(cfg.base_url)))
            assert isinstance(adapter, AnthropicMessagesAdapter)
            msgs = [Message(role="system", content="sys rule"), Message(role="user", content="ask")]
            comp = await adapter.complete(msgs, 100, False, 10.0)
            assert comp.text == "part1 part2"
            assert (comp.input_tokens, comp.output_tokens) == (20, 7)
            req = route.calls[0].request
            assert req.headers["x-api-key"] == "anth-key"
            assert req.headers["anthropic-version"] == "2023-06-01"
            assert b'"system":"sys rule"' in req.content.replace(b": ", b":")

            with pytest.raises(ProviderServerError) as ei:
                await adapter.complete(msgs, 100, False, 10.0)
            assert ei.value.status == 529
        finally:
            await pool.aclose()


@pytest.mark.asyncio
async def test_openai_adapter_sampling_and_length_fields_follow_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "k")
    base = _cfg().model_dump(mode="json")
    default_cfg = ModelConfig.model_validate(base)
    reasoning_cfg = ModelConfig.model_validate({**base, "temperature": None, "max_tokens_param": "max_completion_tokens"})
    assert default_cfg.temperature == 0.0
    ok = httpx.Response(
        200,
        json={"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
    )
    with respx.mock() as mock:
        route = mock.post("https://api.example.com/v1/chat/completions").mock(side_effect=[ok, ok])
        async with httpx.AsyncClient() as client:
            await build_adapter(default_cfg, client).complete([Message(role="user", content="hi")], 50, False, 5.0)
            await build_adapter(reasoning_cfg, client).complete([Message(role="user", content="hi")], 50, False, 5.0)
        first = json.loads(route.calls[0].request.content)
        second = json.loads(route.calls[1].request.content)
    assert first["max_tokens"] == 50 and first["temperature"] == 0
    assert second["max_completion_tokens"] == 50
    assert "max_tokens" not in second and "temperature" not in second


@pytest.mark.asyncio
async def test_anthropic_adapter_omits_temperature_maps_effort_and_rejects_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "anth-key")
    base = _cfg(api="anthropic", base_url="https://api.anthropic.com/v1").model_dump(mode="json")
    base.pop("temperature", None)
    cfg = ModelConfig.model_validate({**base, "reasoning_effort": "low"})
    assert cfg.temperature is None
    with respx.mock() as mock:
        route = mock.post("https://api.anthropic.com/v1/messages").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "answer"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 5, "output_tokens": 2},
                    },
                ),
                httpx.Response(200, json={"content": [], "stop_reason": "refusal", "usage": {"input_tokens": 5, "output_tokens": 0}}),
            ]
        )
        async with httpx.AsyncClient() as client:
            adapter = build_adapter(cfg, client)
            comp = await adapter.complete([Message(role="user", content="q")], 100, True, 5.0)
            assert comp.text == "answer"
            body = json.loads(route.calls[0].request.content)
            assert "temperature" not in body
            assert body["output_config"] == {"effort": "low"}
            with pytest.raises(ProviderClientError):
                await adapter.complete([Message(role="user", content="q")], 100, True, 5.0)
