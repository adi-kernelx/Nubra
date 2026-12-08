from __future__ import annotations

import asyncio
from decimal import Decimal
import random

import pytest

from planner.budget.ledger import BudgetExceededError, Ledger, RequestBudget, cost_usd, estimate_input_tokens
from planner.config import ModelConfig
from planner.llm.breaker import CircuitBreaker
from planner.llm.gateway import LLMGateway, ReliabilityConfig
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.types import AllModelsFailedError, Completion, Message, ProviderTimeoutError


class RandomTokenAdapter:
    def __init__(self, model_id: str, rng: random.Random, max_out: int, timeout_prob: float = 0.0) -> None:
        self.model_id = model_id
        self.rng = rng
        self.max_out = max_out
        self.timeout_prob = timeout_prob
        self.committed_costs: list[Decimal] = []

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int,
        json_mode: bool,
        timeout_s: float,
    ) -> Completion:
        _ = (messages, max_tokens, json_mode, timeout_s)
        await asyncio.sleep(self.rng.uniform(0.0, 0.002))
        if self.timeout_prob > 0.0 and self.rng.random() < self.timeout_prob:
            raise ProviderTimeoutError(self.model_id)
        in_tok = self.rng.randint(10, 80)
        out_tok = self.rng.randint(5, self.max_out)
        return Completion(
            text="ok",
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_id=self.model_id,
            latency_ms=1.0,
        )


@pytest.mark.asyncio
async def test_200_concurrent_calls_exact_decimal_budget() -> None:
    cfg = ModelConfig.model_validate(
        {
            "id": "m1",
            "api": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key_env": "TEST_KEY",
            "model": "m1",
            "price_per_million_tokens": {"input": "1.50", "output": "3.00"},
            "limits": {"requests_per_minute": 100_000, "tokens_per_minute": 10_000_000},
        }
    )
    msgs = [Message(role="user", content="Check retail algo compliance rules")]
    max_tokens = 100
    worst_per_call = cost_usd(cfg, estimate_input_tokens(msgs), max_tokens)
    total_budget = worst_per_call * Decimal("120")

    ledger = Ledger(total_budget)
    rng = random.Random(42)
    gw = LLMGateway(
        models={"m1": cfg},
        adapters={"m1": RandomTokenAdapter("m1", rng, max_tokens)},  # type: ignore[dict-item]
        limiters={"m1": SlidingWindowLimiter(100_000, 10_000_000, model_id="m1")},
        breakers={"m1": CircuitBreaker()},
        ledger=ledger,
        retry_cfg=ReliabilityConfig(),
    )

    successes: list[Completion] = []
    budget_errors = 0

    async def one_call() -> None:
        nonlocal budget_errors
        rb = RequestBudget(cap_usd=worst_per_call * Decimal("2"), ledger=ledger)
        try:
            comp = await gw.complete("draft", ["m1"], msgs, max_tokens, False, 1e12, rb)
            successes.append(comp)
        except BudgetExceededError:
            budget_errors += 1

    await asyncio.gather(*(one_call() for _ in range(200)))

    assert len(successes) >= 120
    assert budget_errors > 0
    assert len(successes) + budget_errors == 200
    assert ledger.spent <= ledger.total_usd

    expected_cost = sum((cost_usd(cfg, c.input_tokens, c.output_tokens) for c in successes), Decimal("0"))
    assert ledger.spent == expected_cost
    assert ledger.input_tokens == sum(c.input_tokens for c in successes)
    assert ledger.output_tokens == sum(c.output_tokens for c in successes)
    assert ledger.reserved == Decimal("0")


@pytest.mark.asyncio
async def test_200_concurrent_calls_20pct_timeouts_exact_decimal_budget() -> None:
    cfg = ModelConfig.model_validate(
        {
            "id": "m1",
            "api": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key_env": "TEST_KEY",
            "model": "m1",
            "price_per_million_tokens": {"input": "1.50", "output": "3.00"},
            "limits": {"requests_per_minute": 100_000, "tokens_per_minute": 10_000_000},
        }
    )
    msgs = [Message(role="user", content="Check retail algo compliance rules")]
    max_tokens = 100
    est_in = estimate_input_tokens(msgs)
    worst_per_call = cost_usd(cfg, est_in, max_tokens)
    total_budget = worst_per_call * Decimal("120")

    ledger = Ledger(total_budget)
    rng = random.Random(99)
    adapter = RandomTokenAdapter("m1", rng, max_tokens, timeout_prob=0.20)
    gw = LLMGateway(
        models={"m1": cfg},
        adapters={"m1": adapter},  # type: ignore[dict-item]
        limiters={"m1": SlidingWindowLimiter(100_000, 10_000_000, model_id="m1")},
        breakers={"m1": CircuitBreaker(failure_threshold=1000)},
        ledger=ledger,
        retry_cfg=ReliabilityConfig(attempts_per_model=2, backoff_base_s=0.0, backoff_cap_s=0.0),
    )

    budgets: list[RequestBudget] = []
    successes: list[Completion] = []

    async def one_call() -> None:
        rb = RequestBudget(cap_usd=worst_per_call * Decimal("3"), ledger=ledger)
        budgets.append(rb)
        try:
            comp = await gw.complete("draft", ["m1"], msgs, max_tokens, False, 1e12, rb)
            successes.append(comp)
        except (BudgetExceededError, AllModelsFailedError):
            pass

    await asyncio.gather(*(one_call() for _ in range(200)))

    timeout_attempts = sum(
        1 for rb in budgets for att in rb.attempts if att.outcome == "ProviderTimeoutError"
    )
    assert timeout_attempts > 0
    committed_sum = sum(
        (cost_usd(cfg, est_in, 0) for rb in budgets for att in rb.attempts if att.outcome == "ProviderTimeoutError"),
        Decimal("0"),
    ) + sum((cost_usd(cfg, c.input_tokens, c.output_tokens) for c in successes), Decimal("0"))

    assert ledger.spent <= ledger.total_usd
    assert ledger.spent == committed_sum
    assert ledger.spent == sum((rb.spent for rb in budgets), Decimal("0"))
    assert ledger.reserved == Decimal("0")
