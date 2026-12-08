from __future__ import annotations

from planner.llm.breaker import CircuitBreaker


def test_breaker_opens_half_opens_probes_and_closes() -> None:
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=5, window_s=30.0, cooldown_s=20.0, clock=lambda: now[0])
    assert cb.state == "CLOSED"

    for _ in range(4):
        assert cb.allow() is True
        cb.record_failure()
        assert cb.state == "CLOSED"

    cb.record_failure()
    assert cb.state == "OPEN"
    assert cb.allow() is False

    now[0] = 19.9
    assert cb.allow() is False

    now[0] = 20.0
    assert cb.allow() is True
    assert cb.state == "HALF_OPEN"
    assert cb.allow() is False  # only 1 probe allowed

    cb.record_failure()
    assert cb.state == "OPEN"

    now[0] = 40.0
    assert cb.allow() is True
    assert cb.state == "HALF_OPEN"
    cb.record_success()
    assert cb.state == "CLOSED"
    assert cb.allow() is True
