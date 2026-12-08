from __future__ import annotations

from collections import deque
import time
from typing import Callable, Literal

BreakerState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        window_s: float = 30.0,
        cooldown_s: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._state: BreakerState = "CLOSED"
        self._failures: deque[float] = deque()
        self._opened_at: float = 0.0
        self._probe_in_flight: bool = False

    @property
    def state(self) -> BreakerState:
        return self._state

    def is_available(self) -> bool:
        if self._state == "CLOSED":
            return True
        if self._state == "OPEN":
            return (self._clock() - self._opened_at) >= self.cooldown_s
        return not self._probe_in_flight

    def allow(self) -> bool:
        if self._state == "CLOSED":
            return True
        if self._state == "OPEN":
            if (self._clock() - self._opened_at) >= self.cooldown_s:
                self._state = "HALF_OPEN"
                self._probe_in_flight = True
                return True
            return False
        if not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def release_probe(self) -> None:
        if self._state == "HALF_OPEN":
            self._probe_in_flight = False

    def record_success(self) -> None:
        self._failures.clear()
        self._state = "CLOSED"
        self._probe_in_flight = False

    def record_failure(self) -> None:
        now = self._clock()
        if self._state == "HALF_OPEN":
            self._state = "OPEN"
            self._opened_at = now
            self._probe_in_flight = False
            return
        self._failures.append(now)
        while self._failures and (now - self._failures[0]) > self.window_s:
            self._failures.popleft()
        if len(self._failures) >= self.failure_threshold:
            self._state = "OPEN"
            self._opened_at = now
            self._probe_in_flight = False
