from __future__ import annotations

from decimal import Decimal
import random
import pytest

from planner.budget.ledger import Ledger, RequestBudget, cost_usd, estimate_input_tokens
from planner.config import ModelConfig
from planner.llm.breaker import CircuitBreaker
from planner.llm.gateway import LLMGateway, ReliabilityConfig
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.types import (
    Completion,
    Message,
    ProviderClientError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitedError,
)


def _model(mid: str, in_p: str = "1.0", out_p: str = "2.0") -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "id": mid,
            "api": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key_env": "TEST_KEY",
            "model": mid,
            "price_per_million_tokens": {"input": in_p, "output": out_p},
            "limits": {"requests_per_minute": 1000, "tokens_per_minute": 1_000_000},
        }
    )


class FakeAdapter:
    def __init__(self, model_id: str, outcomes: list[Completion | Exception]) -> None:
        self.model_id = model_id
        self.outcomes = list(outcomes)
        self.calls = 0

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int,
        json_mode: bool,
        timeout_s: float,
    ) -> Completion:
        _ = (messages, max_tokens, json_mode, timeout_s)
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _build_gw(
    adapters: dict[str, FakeAdapter],
    models: dict[str, ModelConfig],
    sleeps: list[float],
    now: list[float],
    total: Decimal = Decimal("10"),
    rng: random.Random | None = None,
) -> tuple[LLMGateway, Ledger, dict[str, CircuitBreaker], dict[str, SlidingWindowLimiter]]:
    ledger = Ledger(total)
    limiters = {mid: SlidingWindowLimiter(1000, 1_000_000, clock=lambda: now[0], model_id=mid) for mid in models}
    breakers = {mid: CircuitBreaker(clock=lambda: now[0]) for mid in models}

    async def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    gw = LLMGateway(
        models=models,
        adapters=adapters,  # type: ignore[arg-type]
        limiters=limiters,
        breakers=breakers,
        ledger=ledger,
        retry_cfg=ReliabilityConfig(attempts_per_model=2),
        clock=lambda: now[0],
        sleep=fake_sleep,
        rng=rng,
    )
    return gw, ledger, breakers, limiters


@pytest.mark.asyncio
async def test_gateway_fallback_on_500() -> None:
    models = {"A": _model("A"), "B": _model("B")}
    a = FakeAdapter("A", [ProviderServerError("A", 500), ProviderServerError("A", 500)])
    b = FakeAdapter("B", [Completion(text="ok-B", input_tokens=10, output_tokens=5, model_id="B", latency_ms=1.0)])
    sleeps: list[float] = []
    gw, ledger, _, _ = _build_gw({"A": a, "B": b}, models, sleeps, [0.0])
    rb = RequestBudget(Decimal("1"), ledger)
    comp = await gw.complete("draft", ["A", "B"], [Message(role="user", content="hi")], 50, False, 100.0, rb)
    assert comp.text == "ok-B"
    assert a.calls == 2 and b.calls == 1
    assert ledger.reserved == Decimal("0")


@pytest.mark.asyncio
async def test_gateway_open_breaker_skips_model() -> None:
    models = {"A": _model("A"), "B": _model("B")}
    a = FakeAdapter("A", [Completion(text="bad", input_tokens=1, output_tokens=1, model_id="A", latency_ms=1.0)])
    b = FakeAdapter("B", [Completion(text="ok-B", input_tokens=10, output_tokens=5, model_id="B", latency_ms=1.0)])
    gw, ledger, breakers, _ = _build_gw({"A": a, "B": b}, models, [], [0.0])
    for _ in range(5):
        breakers["A"].record_failure()
    rb = RequestBudget(Decimal("1"), ledger)
    comp = await gw.complete("draft", ["A", "B"], [Message(role="user", content="hi")], 50, False, 100.0, rb)
    assert comp.model_id == "B"
    assert a.calls == 0


@pytest.mark.asyncio
async def test_gateway_honours_retry_after() -> None:
    models = {"A": _model("A")}
    a = FakeAdapter(
        "A",
        [
            RateLimitedError("A", retry_after_s=3.5),
            Completion(text="ok", input_tokens=10, output_tokens=5, model_id="A", latency_ms=1.0),
        ],
    )
    sleeps: list[float] = []
    gw, ledger, _, _ = _build_gw({"A": a}, models, sleeps, [0.0])
    rb = RequestBudget(Decimal("1"), ledger)
    comp = await gw.complete("draft", ["A"], [Message(role="user", content="hi")], 50, False, 100.0, rb)
    assert comp.text == "ok"
    assert sleeps and sleeps[0] >= 3.5


@pytest.mark.asyncio
async def test_gateway_client_error_not_retried_and_no_breaker_trip() -> None:
    models = {"A": _model("A"), "B": _model("B")}
    a = FakeAdapter("A", [ProviderClientError("A", 400)])
    b = FakeAdapter("B", [Completion(text="ok-B", input_tokens=10, output_tokens=5, model_id="B", latency_ms=1.0)])
    gw, ledger, breakers, _ = _build_gw({"A": a, "B": b}, models, [], [0.0])
    rb = RequestBudget(Decimal("1"), ledger)
    comp = await gw.complete("draft", ["A", "B"], [Message(role="user", content="hi")], 50, False, 100.0, rb)
    assert comp.model_id == "B"
    assert a.calls == 1
    assert breakers["A"].state == "CLOSED"


@pytest.mark.asyncio
async def test_gateway_timeout_charges_estimated_input() -> None:
    models = {"A": _model("A", "2.0", "4.0"), "B": _model("B", "2.0", "4.0")}
    a = FakeAdapter("A", [ProviderTimeoutError("A"), ProviderTimeoutError("A")])
    b = FakeAdapter("B", [Completion(text="ok", input_tokens=10, output_tokens=5, model_id="B", latency_ms=1.0)])
    gw, ledger, _, _ = _build_gw({"A": a, "B": b}, models, [], [0.0])
    msgs = [Message(role="user", content="hello world")]
    est_in = estimate_input_tokens(msgs)
    rb = RequestBudget(Decimal("1"), ledger)
    await gw.complete("draft", ["A", "B"], msgs, 50, False, 100.0, rb)

    expected = cost_usd(models["A"], est_in, 0) * 2 + cost_usd(models["B"], 10, 5)
    assert ledger.spent == expected
    assert ledger.input_tokens == est_in * 2 + 10
    assert ledger.output_tokens == 5
    assert ledger.reserved == Decimal("0")


@pytest.mark.asyncio
async def test_gateway_500_then_success_records_two_limiter_entries() -> None:
    models = {"A": _model("A")}
    a = FakeAdapter(
        "A",
        [
            ProviderServerError("A", 500),
            Completion(text="ok", input_tokens=10, output_tokens=5, model_id="A", latency_ms=1.0),
        ],
    )
    gw, _, _, limiters = _build_gw({"A": a}, models, [], [0.0])
    rb = RequestBudget(Decimal("1"), gw.ledger)
    comp = await gw.complete("draft", ["A"], [Message(role="user", content="hi")], 50, False, 100.0, rb)
    assert comp.text == "ok"
    assert a.calls == 2
    assert len(limiters["A"]._entries) == 2


@pytest.mark.asyncio
async def test_gateway_timeout_then_success_charges_both_exactly() -> None:
    models = {"A": _model("A", "2.0", "4.0")}
    a = FakeAdapter(
        "A",
        [
            ProviderTimeoutError("A"),
            Completion(text="ok", input_tokens=12, output_tokens=8, model_id="A", latency_ms=1.0),
        ],
    )
    gw, ledger, _, _ = _build_gw({"A": a}, models, [], [0.0])
    msgs = [Message(role="user", content="hello world")]
    est_in = estimate_input_tokens(msgs)
    rb = RequestBudget(Decimal("1"), ledger)
    await gw.complete("draft", ["A"], msgs, 50, False, 100.0, rb)

    expected = cost_usd(models["A"], est_in, 0) + cost_usd(models["A"], 12, 8)
    assert ledger.spent == expected
    assert ledger.reserved == Decimal("0")


@pytest.mark.asyncio
async def test_gateway_half_open_client_error_releases_probe() -> None:
    now = [0.0]
    models = {"A": _model("A"), "B": _model("B")}
    a = FakeAdapter(
        "A",
        [
            ProviderClientError("A", 400),
            Completion(text="ok-A", input_tokens=5, output_tokens=5, model_id="A", latency_ms=1.0),
        ],
    )
    b = FakeAdapter("B", [Completion(text="ok-B", input_tokens=5, output_tokens=5, model_id="B", latency_ms=1.0)])
    gw, ledger, breakers, _ = _build_gw({"A": a, "B": b}, models, [], now)
    for _ in range(5):
        breakers["A"].record_failure()
    now[0] = 20.0  # past cooldown

    rb1 = RequestBudget(Decimal("1"), ledger)
    c1 = await gw.complete("draft", ["A", "B"], [Message(role="user", content="hi")], 50, False, 100.0, rb1)
    assert c1.model_id == "B"
    assert breakers["A"].state == "HALF_OPEN"
    assert breakers["A"].is_available() is True

    rb2 = RequestBudget(Decimal("1"), ledger)
    c2 = await gw.complete("draft", ["A", "B"], [Message(role="user", content="hi")], 50, False, 100.0, rb2)
    assert c2.model_id == "A"
    assert breakers["A"].state == "CLOSED"


@pytest.mark.asyncio
async def test_gateway_half_open_limiter_refusal_preserves_probe() -> None:
    now = [0.0]
    models = {"A": _model("A"), "B": _model("B")}
    a = FakeAdapter("A", [Completion(text="ok-A", input_tokens=5, output_tokens=5, model_id="A", latency_ms=1.0)])
    b = FakeAdapter("B", [Completion(text="ok-B", input_tokens=5, output_tokens=5, model_id="B", latency_ms=1.0)])
    gw, ledger, breakers, limiters = _build_gw({"A": a, "B": b}, models, [], now)
    limiters["A"] = SlidingWindowLimiter(1, 1000, safety=0.9, clock=lambda: now[0], model_id="A")
    await limiters["A"].acquire(10, deadline=100.0)  # saturate rpm=1 at t=0
    for _ in range(5):
        breakers["A"].record_failure()
    now[0] = 20.0  # cooldown elapsed, but rpm=1 window still saturated until t=60

    rb1 = RequestBudget(Decimal("1"), ledger)
    c1 = await gw.complete("draft", ["A", "B"], [Message(role="user", content="hi")], 50, False, 25.0, rb1)
    assert c1.model_id == "B"
    assert a.calls == 0
    assert breakers["A"].state == "OPEN"
    assert breakers["A"].is_available() is True

    now[0] = 60.0
    rb2 = RequestBudget(Decimal("1"), ledger)
    c2 = await gw.complete("draft", ["A", "B"], [Message(role="user", content="hi")], 50, False, 100.0, rb2)
    assert c2.model_id == "A"
    assert breakers["A"].state == "CLOSED"


@pytest.mark.asyncio
async def test_gateway_seeded_rng_deterministic_backoff() -> None:
    async def run_once(seed: int) -> list[float]:
        models = {"A": _model("A")}
        a = FakeAdapter(
            "A",
            [
                ProviderServerError("A", 500),
                Completion(text="ok", input_tokens=1, output_tokens=1, model_id="A", latency_ms=1.0),
            ],
        )
        sleeps: list[float] = []
        gw, ledger, _, _ = _build_gw({"A": a}, models, sleeps, [0.0], rng=random.Random(seed))
        rb = RequestBudget(Decimal("1"), ledger)
        await gw.complete("draft", ["A"], [Message(role="user", content="hi")], 50, False, 100.0, rb)
        return sleeps

    s1 = await run_once(12345)
    s2 = await run_once(12345)
    assert s1 == s2 and len(s1) == 1 and 0.0 <= s1[0] <= 0.5


@pytest.mark.asyncio
async def test_gateway_request_too_large_falls_back_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    models = {"A": _model("A"), "B": _model("B")}
    a = FakeAdapter("A", [Completion(text="ok-A", input_tokens=1, output_tokens=1, model_id="A", latency_ms=1.0)])
    b = FakeAdapter("B", [Completion(text="ok-B", input_tokens=10, output_tokens=5, model_id="B", latency_ms=1.0)])
    gw, ledger, _, limiters = _build_gw({"A": a, "B": b}, models, [], [0.0])
    limiters["A"] = SlidingWindowLimiter(10, 100, safety=0.9, model_id="A")
    limiters["B"] = SlidingWindowLimiter(10, 10000, safety=0.9, model_id="B")

    caplog.set_level("INFO", logger="planner.llm.gateway")
    rb = RequestBudget(Decimal("1"), ledger)
    comp = await gw.complete("draft", ["A", "B"], [Message(role="user", content="hi" * 200)], 50, False, 100.0, rb)

    assert comp.model_id == "B"
    assert a.calls == 0
    assert any(att.model_id == "A" and att.outcome == "RequestTooLargeError" for att in rb.attempts)
    assert any("RequestTooLargeError" in rec.message and "A" in rec.message for rec in caplog.records)
