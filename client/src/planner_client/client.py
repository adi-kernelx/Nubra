from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import random
import time
from typing import Any, Awaitable, Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from planner_client.exceptions import APIConnectionError, PlannerError, exception_from_response
from planner_client.models import (
    HealthResponse,
    PlanResponse,
    PlanResult,
    ResponseMeta,
    StatusResponse,
    UsageTotals,
)

T = TypeVar("T", bound=BaseModel)

_RETRY_STATUSES = frozenset({429, 503, 504})
_BACKOFF_BASE_S = 0.5
_BACKOFF_CAP_S = 8.0


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    raw = value.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


def _compute_backoff(attempt: int, retry_after_header: str | None, rng: random.Random) -> float:
    cap = min(_BACKOFF_CAP_S, _BACKOFF_BASE_S * (2**attempt))
    delay = rng.uniform(0.0, cap)
    retry_after = _parse_retry_after(retry_after_header)
    if retry_after is not None:
        delay = max(delay, retry_after)
    return delay


def _decode_response(resp: httpx.Response, schema: type[T]) -> tuple[T, ResponseMeta]:
    meta = ResponseMeta.from_headers(resp.headers)
    if resp.status_code >= 400:
        try:
            payload: Any = resp.json()
        except ValueError:
            payload = None
        raise exception_from_response(resp.status_code, payload, meta, resp.text)

    try:
        data = resp.json()
    except ValueError as exc:
        raise PlannerError(
            f"Malformed JSON in response: {exc}",
            status=resp.status_code,
            type="invalid_json",
            meta=meta,
        ) from exc

    try:
        parsed = schema.model_validate(data)
    except ValidationError as exc:
        raise PlannerError(
            f"Response failed schema validation: {exc}",
            status=resp.status_code,
            type="invalid_json",
            meta=meta,
        ) from exc
    return parsed, meta


class PlannerClient:
    """Synchronous HTTP client for the Compliance Planner API."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 120.0,
        max_retries: int = 2,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep or time.sleep
        self._rng = rng or random.Random()
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def __enter__(self) -> PlannerClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, schema: type[T], json_body: dict[str, Any] | None = None) -> tuple[T, ResponseMeta]:
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.request(method, path, json=json_body)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise APIConnectionError(str(exc), status=None, type="connection_error", meta=None) from exc
                self._sleep(_compute_backoff(attempt, None, self._rng))
                continue

            if resp.status_code in _RETRY_STATUSES and attempt < self.max_retries:
                self._sleep(_compute_backoff(attempt, resp.headers.get("retry-after"), self._rng))
                continue

            return _decode_response(resp, schema)

        raise APIConnectionError("Exhausted retry attempts", status=None, type="connection_error", meta=None)

    def plan(self, scenario: str, max_cost_usd: float | None = None) -> PlanResult:
        """Submit a compliance scenario to POST /v1/plan.

        A retried ``plan()`` call may spend again because the server has no idempotency.
        """
        payload: dict[str, Any] = {"scenario": scenario}
        if max_cost_usd is not None:
            payload["max_cost_usd"] = max_cost_usd
        resp_model, meta = self._request("POST", "/v1/plan", PlanResponse, json_body=payload)
        return PlanResult(response=resp_model, meta=meta)

    def health(self) -> HealthResponse:
        model, _ = self._request("GET", "/healthz", HealthResponse)
        return model

    def usage(self) -> UsageTotals:
        model, _ = self._request("GET", "/v1/usage", UsageTotals)
        return model

    def status(self) -> StatusResponse:
        model, _ = self._request("GET", "/v1/status", StatusResponse)
        return model


class AsyncPlannerClient:
    """Asynchronous HTTP client for the Compliance Planner API."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 120.0,
        max_retries: int = 2,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep or asyncio.sleep
        self._rng = rng or random.Random()
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=transport)

    async def __aenter__(self) -> AsyncPlannerClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(self, method: str, path: str, schema: type[T], json_body: dict[str, Any] | None = None) -> tuple[T, ResponseMeta]:
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.request(method, path, json=json_body)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise APIConnectionError(str(exc), status=None, type="connection_error", meta=None) from exc
                await self._sleep(_compute_backoff(attempt, None, self._rng))
                continue

            if resp.status_code in _RETRY_STATUSES and attempt < self.max_retries:
                await self._sleep(_compute_backoff(attempt, resp.headers.get("retry-after"), self._rng))
                continue

            return _decode_response(resp, schema)

        raise APIConnectionError("Exhausted retry attempts", status=None, type="connection_error", meta=None)

    async def plan(self, scenario: str, max_cost_usd: float | None = None) -> PlanResult:
        """Submit a compliance scenario to POST /v1/plan.

        A retried ``plan()`` call may spend again because the server has no idempotency.
        """
        payload: dict[str, Any] = {"scenario": scenario}
        if max_cost_usd is not None:
            payload["max_cost_usd"] = max_cost_usd
        resp_model, meta = await self._request("POST", "/v1/plan", PlanResponse, json_body=payload)
        return PlanResult(response=resp_model, meta=meta)

    async def health(self) -> HealthResponse:
        model, _ = await self._request("GET", "/healthz", HealthResponse)
        return model

    async def usage(self) -> UsageTotals:
        model, _ = await self._request("GET", "/v1/usage", UsageTotals)
        return model

    async def status(self) -> StatusResponse:
        model, _ = await self._request("GET", "/v1/status", StatusResponse)
        return model
