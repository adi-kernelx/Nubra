from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import heapq

import pytest

from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.types import RateLimitedError, RequestTooLargeError


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self._waiters: list[tuple[float, int, asyncio.Event]] = []
        self._seq = 0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, dt: float) -> None:
        target = self.now + max(0.0, dt)
        ev = asyncio.Event()
        self._seq += 1
        heapq.heappush(self._waiters, (target, self._seq, ev))
        await asyncio.sleep(0)
        while not ev.is_set():
            if self._waiters and self._waiters[0][0] <= target:
                nxt_t, _, nxt_ev = heapq.heappop(self._waiters)
                if nxt_t > self.now:
                    self.now = nxt_t
                nxt_ev.set()
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_sliding_window_50_concurrent_respects_rpm_safety() -> None:
    clock = FakeClock()
    limiter = SlidingWindowLimiter(rpm=10, tpm=100_000, safety=0.9, clock=clock, sleep=clock.sleep, model_id="m1")
    acquired_times: list[float] = []

    async def worker() -> None:
        await limiter.acquire(100, deadline=1000.0)
        acquired_times.append(clock())

    await asyncio.gather(*(worker() for _ in range(50)))
    assert len(acquired_times) == 50
    acquired_times.sort()
    for t0 in acquired_times:
        in_win = [t for t in acquired_times if t0 <= t < t0 + 60.0]
        assert len(in_win) <= 9


@pytest.mark.asyncio
async def test_tpm_enforced_and_reconcile_adjusts_window() -> None:
    clock = FakeClock()
    limiter = SlidingWindowLimiter(rpm=100, tpm=1000, safety=0.9, clock=clock, sleep=clock.sleep, model_id="m1")
    p1 = await limiter.acquire(600, deadline=200.0)
    p1.reconcile(200)  # frees 400 tokens in window (now 200 used out of 900)
    await limiter.acquire(600, deadline=200.0)
    assert clock() == 0.0
    await limiter.acquire(200, deadline=200.0)
    assert clock() >= 60.0


@pytest.mark.asyncio
async def test_request_too_large_and_short_deadline() -> None:
    clock = FakeClock()
    limiter = SlidingWindowLimiter(rpm=10, tpm=1000, safety=0.9, clock=clock, sleep=clock.sleep, model_id="m1")
    with pytest.raises(RequestTooLargeError):
        await limiter.acquire(901, deadline=100.0)

    for _ in range(9):
        await limiter.acquire(50, deadline=100.0)
    with pytest.raises(RateLimitedError):
        await limiter.acquire(50, deadline=10.0)


@pytest.mark.asyncio
async def test_daily_limit_resets_at_utc_midnight() -> None:
    clock = FakeClock()
    cur_dt = [datetime(2026, 12, 9, 23, 59, 0, tzinfo=timezone.utc)]
    limiter = SlidingWindowLimiter(
        rpm=100,
        tpm=100_000,
        safety=1.0,
        clock=clock,
        sleep=clock.sleep,
        requests_per_day=2,
        utc_now=lambda: cur_dt[0],
        model_id="m1",
    )
    await limiter.acquire(10, deadline=100.0)
    await limiter.acquire(10, deadline=100.0)
    with pytest.raises(RateLimitedError):
        await limiter.acquire(10, deadline=100.0)

    cur_dt[0] = cur_dt[0] + timedelta(minutes=2)
    await limiter.acquire(10, deadline=100.0)


@pytest.mark.asyncio
async def test_limiter_rpm_1_grants_one_then_second_after_60s() -> None:
    clock = FakeClock()
    limiter = SlidingWindowLimiter(rpm=1, tpm=10_000, safety=0.9, clock=clock, sleep=clock.sleep, model_id="m1")
    await limiter.acquire(100, deadline=200.0)
    assert clock() == 0.0
    await limiter.acquire(100, deadline=200.0)
    assert clock() >= 60.0


@pytest.mark.asyncio
async def test_reconcile_advances_entry_timestamp_to_completion() -> None:
    clock = FakeClock()
    limiter = SlidingWindowLimiter(rpm=1, tpm=10_000, safety=1.0, clock=clock, sleep=clock.sleep, model_id="m1")
    p = await limiter.acquire(100, deadline=200.0)
    clock.now = 0.5
    p.reconcile(80)
    await limiter.acquire(100, deadline=200.0)
    assert clock() >= 60.5
