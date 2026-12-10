from __future__ import annotations

from typing import Any

from planner_client.models import ResponseMeta


class PlannerError(Exception):
    """Base error raised by the Compliance Planner client."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        type: str = "planner_error",
        meta: ResponseMeta | None = None,
    ) -> None:
        self.status = status
        self.type = type
        self.message = message
        self.meta = meta
        super().__init__(message)


class InvalidRequestError(PlannerError):
    """HTTP 400 invalid_request."""


class BudgetExceededError(PlannerError):
    """HTTP 402 budget_exceeded or budget_exhausted."""


class RateLimitedError(PlannerError):
    """HTTP 429 rate_limited."""


class OverloadedError(PlannerError):
    """HTTP 429 overloaded."""


class BadModelOutputError(PlannerError):
    """HTTP 502 bad_model_output."""


class UpstreamUnavailableError(PlannerError):
    """HTTP 503 upstream_unavailable or not_ready."""


class GatewayTimeoutError(PlannerError):
    """HTTP 504 timeout."""


class InternalServerError(PlannerError):
    """HTTP 500 internal_error."""


class APIConnectionError(PlannerError):
    """Network or transport failure communicating with the server."""


_STATUS_TO_CLASS: dict[int, tuple[type[PlannerError], str]] = {
    400: (InvalidRequestError, "invalid_request"),
    402: (BudgetExceededError, "budget_exceeded"),
    429: (RateLimitedError, "rate_limited"),
    500: (InternalServerError, "internal_error"),
    502: (BadModelOutputError, "bad_model_output"),
    503: (UpstreamUnavailableError, "upstream_unavailable"),
    504: (GatewayTimeoutError, "timeout"),
}


def exception_from_response(
    status: int,
    payload: Any,
    meta: ResponseMeta | None,
    fallback_text: str = "",
) -> PlannerError:
    err_type: str | None = None
    message: str | None = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        err_obj = payload["error"]
        if isinstance(err_obj.get("type"), str):
            err_type = err_obj["type"]
        if isinstance(err_obj.get("message"), str):
            message = err_obj["message"]

    default_cls, default_type = _STATUS_TO_CLASS.get(status, (PlannerError, f"http_{status}"))
    resolved_type = err_type or default_type
    resolved_msg = message or (fallback_text.strip() if fallback_text else f"HTTP {status}")

    if status == 429:
        cls: type[PlannerError] = OverloadedError if resolved_type == "overloaded" else RateLimitedError
    elif status == 402 or resolved_type in ("budget_exceeded", "budget_exhausted"):
        cls = BudgetExceededError
    else:
        cls = default_cls

    return cls(resolved_msg, status=status, type=resolved_type, meta=meta)
