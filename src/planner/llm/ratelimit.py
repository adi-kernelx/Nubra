from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
import time
from typing import Awaitable, Callable

from planner.llm.types import RateLimitedError, RequestTooLargeError


@dataclass
class _Entry:
    ts: float
    tokens: int


class Permit:
    def __init__(self, limiter: SlidingWindowLimiter, entry: _Entry) -> None:
        self._limiter = limiter
        self._entry = entry
        self._reconciled = False

    def reconcile(self, actual_tokens: int) -> None:
        if self._reconciled:
            return
        self._reconciled = True
        delta = actual_tokens - self._entry.tokens
        self._entry.tokens = actual_tokens
        now = self._limiter._clock()
        if now > self._entry.ts:
            self._entry.ts = now
            self._limiter._entries = deque(sorted(self._limiter._entries, key=lambda e: e.ts))
        self._limiter._adjust_daily_tokens(delta)


class SlidingWindowLimiter:
    def __init__(
        self,
        rpm: int,
        tpm: int,
        safety: float = 0.9,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        requests_per_day: int | None = None,
        tokens_per_day: int | None = None,
        utc_now: Callable[[], datetime] | None = None,
        model_id: str = "",
    ) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self.safety = safety
        self.rpm_cap: int = max(1, math.floor(rpm * safety))
        self.tpm_cap: int = max(1, math.floor(tpm * safety))
        self.requests_per_day = requests_per_day
        self.tokens_per_day = tokens_per_day
        self._clock = clock
        self._sleep = sleep
        self._utc_now = utc_now or (lambda: datetime.now(timezone.utc))
        self.model_id = model_id
        self._lock = asyncio.Lock()
        self._entries: deque[_Entry] = deque()
        self._day: date = self._utc_now().date()
        self._daily_reqs = 0
        self._daily_tokens = 0

    async def window_counts(self) -> dict[str, int]:
        """Return active 60s window request and token counts alongside safety-adjusted caps."""
        async with self._lock:
            now = self._clock()
            while self._entries and (now - self._entries[0].ts) >= 60.0:
                self._entries.popleft()
            return {
                "requests": len(self._entries),
                "tokens": sum(e.tokens for e in self._entries),
                "rpm_cap": self.rpm_cap,
                "tpm_cap": self.tpm_cap,
            }

    def _maybe_reset_daily(self) -> None:
        today = self._utc_now().date()
        if today != self._day:
            self._day = today
            self._daily_reqs = 0
            self._daily_tokens = 0

    def _adjust_daily_tokens(self, delta: int) -> None:
        self._daily_tokens = max(0, self._daily_tokens + delta)

    def _seconds_until_utc_midnight(self) -> float:
        now_dt = self._utc_now()
        nxt = datetime.combine(now_dt.date() + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
        return max(1.0, (nxt - now_dt).total_seconds())

    def _earliest_wait(self, now: float, est_tokens: int) -> float:
        rem_count = len(self._entries)
        rem_tokens = sum(e.tokens for e in self._entries)
        for entry in self._entries:
            rem_count -= 1
            rem_tokens -= entry.tokens
            if rem_count + 1 <= self.rpm_cap and rem_tokens + est_tokens <= self.tpm_cap:
                return max(0.0, (entry.ts + 60.0) - now)
        return 60.0

    async def acquire(self, est_tokens: int, deadline: float, model_id: str | None = None) -> Permit:
        mid = model_id or self.model_id
        if est_tokens > self.tpm_cap:
            raise RequestTooLargeError(mid, f"est_tokens={est_tokens} exceeds tpm*safety={self.tpm_cap}")

        while True:
            wait_s = 0.0
            async with self._lock:
                now = self._clock()
                self._maybe_reset_daily()
                if self.requests_per_day is not None and self._daily_reqs + 1 > self.requests_per_day:
                    raise RateLimitedError(mid, self._seconds_until_utc_midnight(), "Daily request limit reached")
                if self.tokens_per_day is not None and self._daily_tokens + est_tokens > self.tokens_per_day:
                    raise RateLimitedError(mid, self._seconds_until_utc_midnight(), "Daily token limit reached")

                while self._entries and (now - self._entries[0].ts) >= 60.0:
                    self._entries.popleft()

                cur_count = len(self._entries)
                cur_tokens = sum(e.tokens for e in self._entries)
                if cur_count + 1 <= self.rpm_cap and cur_tokens + est_tokens <= self.tpm_cap:
                    entry = _Entry(ts=now, tokens=est_tokens)
                    self._entries.append(entry)
                    self._daily_reqs += 1
                    self._daily_tokens += est_tokens
                    return Permit(self, entry)

                wait_s = self._earliest_wait(now, est_tokens)
                if now + wait_s > deadline:
                    raise RateLimitedError(mid, wait_s, "Rate limit wait would exceed deadline")

            await self._sleep(wait_s)
