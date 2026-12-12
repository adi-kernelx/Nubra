from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Awaitable, Callable

from pydantic import BaseModel

from planner.budget.ledger import BudgetExceededError, Ledger, RequestBudget, cost_usd, estimate_input_tokens
from planner.config import ModelConfig
from planner.llm.breaker import CircuitBreaker
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.types import (
    AllModelsFailedError,
    AttemptLog,
    Completion,
    LLMAdapter,
    Message,
    ProviderClientError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitedError,
    RequestTooLargeError,
)

logger = logging.getLogger(__name__)


class ReliabilityConfig(BaseModel):
    attempts_per_model: int = 2
    backoff_base_s: float = 0.5
    backoff_cap_s: float = 8.0
    breaker_failure_threshold: int = 5
    breaker_window_s: float = 30.0
    breaker_cooldown_s: float = 20.0
    limit_safety: float = 0.9


class LLMGateway:
    def __init__(
        self,
        models: dict[str, ModelConfig],
        adapters: dict[str, LLMAdapter],
        limiters: dict[str, SlidingWindowLimiter],
        breakers: dict[str, CircuitBreaker],
        ledger: Ledger,
        retry_cfg: ReliabilityConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.models = models
        self.adapters = adapters
        self.limiters = limiters
        self.breakers = breakers
        self.ledger = ledger
        self.retry_cfg = retry_cfg or ReliabilityConfig()
        self.clock = clock
        self.sleep = sleep
        self.rng = rng if rng is not None else random.Random()

    def _backoff_delay(self, attempt: int, exc: Exception) -> float:
        cap = min(self.retry_cfg.backoff_cap_s, self.retry_cfg.backoff_base_s * (2**attempt))
        wait_s = self.rng.uniform(0.0, cap)
        if isinstance(exc, RateLimitedError) and exc.retry_after_s is not None:
            wait_s = max(wait_s, exc.retry_after_s)
        return wait_s

    async def complete(
        self,
        step: str,
        chain: list[str],
        messages: list[Message],
        max_tokens: int,
        json_mode: bool,
        deadline: float,
        budget: RequestBudget,
    ) -> Completion:
        last_error: Exception | None = None
        last_budget_err: BudgetExceededError | None = None
        est_in = estimate_input_tokens(messages)

        for model_id in chain:
            breaker = self.breakers[model_id]
            cfg = self.models[model_id]
            if not breaker.is_available():
                logger.info("Skipping %s for step %s: breaker_open", model_id, step)
                budget.attempts.append(AttemptLog(step, model_id, "breaker_open", 0.0))
                continue

            model_max = max_tokens + cfg.extra_output_tokens
            worst = cost_usd(cfg, est_in, model_max)
            for attempt in range(self.retry_cfg.attempts_per_model):
                rem_s = deadline - self.clock()
                if rem_s <= 0:
                    last_error = ProviderTimeoutError(model_id, "Deadline exceeded before attempt")
                    budget.attempts.append(AttemptLog(step, model_id, "deadline_exceeded", 0.0))
                    break
                if not breaker.is_available():
                    budget.attempts.append(AttemptLog(step, model_id, "breaker_open", 0.0))
                    break

                try:
                    res = await budget.reserve(worst)
                except BudgetExceededError as exc:
                    if exc.scope == "global":
                        raise
                    last_budget_err = exc
                    budget.attempts.append(AttemptLog(step, model_id, "budget_exceeded_request", 0.0))
                    break

                probed = False
                try:
                    try:
                        permit = await self.limiters[model_id].acquire(est_in + model_max, deadline, model_id)
                    except (RequestTooLargeError, RateLimitedError) as exc:
                        logger.info("Skipping %s for step %s: %s", model_id, step, type(exc).__name__)
                        await budget.release(res)
                        last_error = exc
                        budget.attempts.append(AttemptLog(step, model_id, type(exc).__name__, 0.0))
                        break

                    if not breaker.allow():
                        await budget.release(res)
                        budget.attempts.append(AttemptLog(step, model_id, "breaker_open", 0.0))
                        break
                    probed = True

                    t0 = self.clock()
                    try:
                        comp = await self.adapters[model_id].complete(
                            messages, model_max, json_mode, min(cfg.timeout_s, max(0.001, deadline - self.clock()))
                        )
                    except ProviderTimeoutError as exc:
                        probed = False
                        last_error = exc
                        await budget.commit(res, cost_usd(cfg, est_in, 0), est_in, 0)
                        permit.reconcile(est_in)
                        breaker.record_failure()
                        budget.attempts.append(AttemptLog(step, model_id, "ProviderTimeoutError", (self.clock() - t0) * 1000.0))
                    except (RateLimitedError, ProviderServerError) as exc:
                        probed = False
                        last_error = exc
                        await budget.release(res)
                        breaker.record_failure()
                        budget.attempts.append(AttemptLog(step, model_id, type(exc).__name__, (self.clock() - t0) * 1000.0))
                    except ProviderClientError as exc:
                        probed = False
                        last_error = exc
                        await budget.release(res)
                        breaker.release_probe()
                        budget.attempts.append(AttemptLog(step, model_id, "ProviderClientError", (self.clock() - t0) * 1000.0))
                        break
                    else:
                        probed = False
                        actual = cost_usd(cfg, comp.input_tokens, comp.output_tokens)
                        await budget.commit(res, actual, comp.input_tokens, comp.output_tokens)
                        permit.reconcile(comp.input_tokens + comp.output_tokens)
                        breaker.record_success()
                        budget.attempts.append(AttemptLog(step, model_id, "ok", (self.clock() - t0) * 1000.0))
                        return comp
                except asyncio.CancelledError:
                    if not res.settled:
                        await asyncio.shield(budget.release(res))
                    if probed:
                        breaker.release_probe()
                    raise

                if attempt + 1 >= self.retry_cfg.attempts_per_model:
                    break
                wait_s = self._backoff_delay(attempt, last_error)
                if self.clock() + wait_s >= deadline:
                    break
                await self.sleep(wait_s)

        if last_error is None and last_budget_err is not None:
            raise last_budget_err
        err_name = type(last_error).__name__ if last_error else "NoModelAvailable"
        raise AllModelsFailedError(step, err_name, attempts=list(budget.attempts))
