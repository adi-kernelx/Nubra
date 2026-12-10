from __future__ import annotations

from decimal import Decimal
import json
import random

import httpx
import pytest

from planner_client import (
    APIConnectionError,
    AsyncPlannerClient,
    BadModelOutputError,
    BudgetExceededError,
    GatewayTimeoutError,
    InternalServerError,
    InvalidRequestError,
    OverloadedError,
    PlannerClient,
    PlannerError,
    RateLimitedError,
    UpstreamUnavailableError,
)


def _sample_plan_payload() -> dict:
    return {
        "plan": [
            {
                "step": "Bind each client API key to a static IP",
                "why": "Mandated by SEBI circular",
                "citations": [
                    {
                        "document": "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf",
                        "page": 3,
                        "quote": "unique vendor client specific API key and static IP",
                    }
                ],
            }
        ],
        "not_allowed": [],
        "open_questions": [],
        "usage": {
            "cost_usd": 0.001234,
            "input_tokens": 300,
            "output_tokens": 90,
            "latency_ms": 420,
            "models": [{"step": "analyze", "model": "mock-fast"}, {"step": "draft", "model": "mock-strong"}],
        },
    }


def _spend_headers(req_id: str = "abc123", cost: str = "0.00123456", in_tok: str = "300", out_tok: str = "90") -> dict[str, str]:
    return {
        "X-Request-Id": req_id,
        "X-Cost-USD": cost,
        "X-Input-Tokens": in_tok,
        "X-Output-Tokens": out_tok,
    }


def test_sync_plan_health_usage_status_and_meta() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/plan":
            return httpx.Response(200, json=_sample_plan_payload(), headers=_spend_headers())
        if request.url.path == "/healthz":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/usage":
            return httpx.Response(
                200,
                json={"spent": "0.00123456", "reserved": "0", "total": "5", "input_tokens": 300, "output_tokens": 90},
            )
        if request.url.path == "/v1/status":
            return httpx.Response(
                200,
                json={"models": {"mock-fast": {"breaker": "CLOSED", "window": {"requests": 1, "tokens": 100}}}, "rerank_shed": 2},
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    transport = httpx.MockTransport(handler)
    with PlannerClient("http://mock.local", transport=transport) as client:
        res = client.plan("A stockbroker wants retail clients to run Python algos via API.", max_cost_usd=0.05)
        assert len(res.response.plan) == 1
        assert res.meta.request_id == "abc123"
        assert res.meta.cost_usd == Decimal("0.00123456")
        assert res.meta.input_tokens == 300
        assert res.meta.output_tokens == 90

        assert client.health().status == "ok"
        usage = client.usage()
        assert usage.spent == Decimal("0.00123456")
        assert usage.reserved == Decimal("0")
        st = client.status()
        assert st.rerank_shed == 2
        assert st.models["mock-fast"].breaker == "CLOSED"


@pytest.mark.parametrize(
    ("status", "err_type", "exc_cls"),
    [
        (400, "invalid_request", InvalidRequestError),
        (402, "budget_exceeded", BudgetExceededError),
        (402, "budget_exhausted", BudgetExceededError),
        (429, "rate_limited", RateLimitedError),
        (429, "overloaded", OverloadedError),
        (500, "internal_error", InternalServerError),
        (502, "bad_model_output", BadModelOutputError),
        (503, "upstream_unavailable", UpstreamUnavailableError),
        (504, "timeout", GatewayTimeoutError),
    ],
)
def test_error_mapping_carries_status_type_message_and_meta(status: int, err_type: str, exc_cls: type[PlannerError]) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={"error": {"type": err_type, "message": f"msg for {err_type}"}},
            headers=_spend_headers(req_id="err99", cost="0.000180", in_tok="100", out_tok="40"),
        )

    transport = httpx.MockTransport(handler)
    with PlannerClient("http://mock.local", max_retries=0, transport=transport) as client:
        with pytest.raises(exc_cls) as ei:
            client.plan("A valid compliance scenario text for testing errors.")
        err = ei.value
        assert err.status == status
        assert err.type == err_type
        assert err.message == f"msg for {err_type}"
        assert err.meta is not None
        assert err.meta.request_id == "err99"
        assert err.meta.cost_usd == Decimal("0.000180")
        assert err.meta.input_tokens == 100
        assert err.meta.output_tokens == 40


def test_network_error_maps_to_api_connection_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("connection refused", request=request)

    sleeps: list[float] = []
    client = PlannerClient(
        "http://mock.local",
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        rng=random.Random(0),
    )
    with pytest.raises(APIConnectionError) as ei:
        client.plan("A valid compliance scenario text for connection error test.")
    client.close()
    assert calls == 3
    assert len(sleeps) == 2
    assert ei.value.status is None
    assert ei.value.type == "connection_error"


def test_429_retried_then_succeeds() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, json={"error": {"type": "rate_limited", "message": "slow down"}})
        return httpx.Response(200, json=_sample_plan_payload(), headers=_spend_headers())

    with PlannerClient(
        "http://mock.local",
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        rng=random.Random(1),
    ) as client:
        res = client.plan("A stockbroker wants retail clients to run Python algos via API.")
        assert res.meta.request_id == "abc123"
    assert calls == 2
    assert len(sleeps) == 1


@pytest.mark.parametrize(("status", "err_type"), [(400, "invalid_request"), (402, "budget_exceeded"), (500, "internal_error"), (502, "bad_model_output")])
def test_non_retryable_errors_not_retried(status: int, err_type: str) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"error": {"type": err_type, "message": "no retry"}})

    with PlannerClient(
        "http://mock.local",
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        with pytest.raises(PlannerError):
            client.plan("A valid compliance scenario text for no-retry test.")
    assert calls == 1


def test_retry_after_honored() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                json={"error": {"type": "rate_limited", "message": "retry later"}},
                headers={"Retry-After": "4.5"},
            )
        return httpx.Response(200, json=_sample_plan_payload(), headers=_spend_headers())

    with PlannerClient(
        "http://mock.local",
        max_retries=1,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        rng=random.Random(42),
    ) as client:
        client.plan("A stockbroker wants retail clients to run Python algos via API.")

    assert calls == 2
    assert len(sleeps) == 1
    assert sleeps[0] >= 4.5


@pytest.mark.asyncio
async def test_async_client_retry_and_success() -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(dt: float) -> None:
        sleeps.append(dt)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.url.path == "/v1/plan" and calls == 1:
            return httpx.Response(
                503,
                json={"error": {"type": "upstream_unavailable", "message": "try again"}},
                headers={"Retry-After": "1.2"},
            )
        if request.url.path == "/v1/plan":
            return httpx.Response(200, json=_sample_plan_payload(), headers=_spend_headers(req_id="async1"))
        return httpx.Response(200, json={"status": "ok"})

    async with AsyncPlannerClient(
        "http://mock.local",
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep=fake_sleep,
        rng=random.Random(0),
    ) as client:
        res = await client.plan("A stockbroker wants retail clients to run Python algos via API.")
        assert res.meta.request_id == "async1"
        assert res.meta.cost_usd == Decimal("0.00123456")
        assert (await client.health()).status == "ok"

    assert calls == 3
    assert len(sleeps) == 1
    assert sleeps[0] >= 1.2


def test_malformed_json_raises_planner_error() -> None:
    def bad_json(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not valid json", headers=_spend_headers(req_id="bad1"))

    with PlannerClient("http://mock.local", max_retries=2, transport=httpx.MockTransport(bad_json)) as client:
        with pytest.raises(PlannerError) as ei:
            client.plan("A stockbroker wants retail clients to run Python algos via API.")
        assert ei.value.type == "invalid_json"
        assert ei.value.meta is not None
        assert ei.value.meta.request_id == "bad1"

    def bad_schema(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps({"wrong": "shape"}).encode("utf-8"))

    with PlannerClient("http://mock.local", max_retries=0, transport=httpx.MockTransport(bad_schema)) as client:
        with pytest.raises(PlannerError) as ei2:
            client.plan("A stockbroker wants retail clients to run Python algos via API.")
        assert ei2.value.type == "invalid_json"
