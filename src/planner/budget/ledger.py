from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from decimal import Decimal
import logging
import math
from typing import Literal

from planner.config import ModelConfig
from planner.llm.types import AttemptLog, Message

logger = logging.getLogger(__name__)
ZERO = Decimal("0")


def cost_usd(cfg: ModelConfig, in_tok: int, out_tok: int) -> Decimal:
    return (
        Decimal(in_tok) * cfg.price_per_million_tokens.input
        + Decimal(out_tok) * cfg.price_per_million_tokens.output
    ) / Decimal(1_000_000)


def estimate_input_tokens(messages: list[Message]) -> int:
    return sum(math.ceil(len(m.content) / 3) + 8 for m in messages)


class BudgetExceededError(Exception):
    def __init__(self, scope: Literal["request", "global"], needed: Decimal, remaining: Decimal) -> None:
        self.scope = scope
        self.needed = needed
        self.remaining = remaining
        super().__init__(f"{scope} budget exceeded: needed={needed}, remaining={remaining}")


@dataclass
class Reservation:
    amount: Decimal
    request_budget: RequestBudget
    settled: bool = False


class Ledger:
    def __init__(self, total_usd: Decimal) -> None:
        self.total_usd = Decimal(total_usd)
        self.spent = ZERO
        self.reserved = ZERO
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = asyncio.Lock()


@dataclass
class RequestBudget:
    cap_usd: Decimal
    ledger: Ledger
    spent: Decimal = ZERO
    reserved: Decimal = ZERO
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: list[AttemptLog] = field(default_factory=list)

    async def reserve(self, amount: Decimal) -> Reservation:
        amt = Decimal(amount)
        async with self.ledger._lock:
            req_rem = self.cap_usd - self.spent - self.reserved
            if amt > req_rem:
                raise BudgetExceededError("request", amt, max(ZERO, req_rem))
            glob_rem = self.ledger.total_usd - self.ledger.spent - self.ledger.reserved
            if amt > glob_rem:
                raise BudgetExceededError("global", amt, max(ZERO, glob_rem))
            self.reserved += amt
            self.ledger.reserved += amt
            return Reservation(amount=amt, request_budget=self)

    async def commit(self, res: Reservation, actual_cost: Decimal, in_tok: int, out_tok: int) -> None:
        actual = Decimal(actual_cost)
        async with self.ledger._lock:
            if res.settled:
                return
            res.settled = True
            if actual > res.amount:
                logger.warning("Actual cost %s exceeded reserved %s", actual, res.amount)
            self.reserved -= res.amount
            self.ledger.reserved -= res.amount
            self.spent += actual
            self.ledger.spent += actual
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            self.ledger.input_tokens += in_tok
            self.ledger.output_tokens += out_tok

    async def release(self, res: Reservation) -> None:
        async with self.ledger._lock:
            if res.settled:
                return
            res.settled = True
            self.reserved -= res.amount
            self.ledger.reserved -= res.amount
