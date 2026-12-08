from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from planner.api.schemas import PlanRequest, PlanResponse, UsageTotalsResponse
from planner.api.state import AppState, build_app_state
from planner.budget.ledger import BudgetExceededError
from planner.llm.types import AllModelsFailedError
from planner.pipeline.jsonparse import BadModelOutputError
from planner.pipeline.orchestrator import plan

logger = logging.getLogger(__name__)


class OverloadedError(Exception):
    pass


def _err(status: int, err_type: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": err_type, "message": message}})


def create_app(state: AppState | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state is not None:
            app.state.app_state = state
            yield
        else:
            built = build_app_state()
            app.state.app_state = built
            try:
                yield
            finally:
                await built.pool.aclose()

    app = FastAPI(title="Compliance Planner", lifespan=lifespan)
    if state is not None:
        app.state.app_state = state

    @app.exception_handler(RequestValidationError)
    async def _validation_err(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _err(400, "invalid_request", str(exc))

    @app.exception_handler(OverloadedError)
    async def _overloaded(_: Request, __: OverloadedError) -> JSONResponse:
        return _err(429, "overloaded", "Server is at maximum concurrent capacity")

    @app.exception_handler(BudgetExceededError)
    async def _budget_err(_: Request, exc: BudgetExceededError) -> JSONResponse:
        err_type = "budget_exceeded" if exc.scope == "request" else "budget_exhausted"
        return _err(402, err_type, str(exc))

    @app.exception_handler(AllModelsFailedError)
    async def _all_failed(_: Request, exc: AllModelsFailedError) -> JSONResponse:
        if exc.last_error_type in ("RateLimitedError", "RequestTooLargeError"):
            return _err(429, "rate_limited", str(exc))
        if exc.last_error_type == "ProviderTimeoutError":
            return _err(504, "timeout", str(exc))
        return _err(503, "upstream_unavailable", str(exc))

    @app.exception_handler(BadModelOutputError)
    async def _bad_output(_: Request, exc: BadModelOutputError) -> JSONResponse:
        return _err(502, "bad_model_output", str(exc))

    @app.exception_handler(Exception)
    async def _internal_err(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return _err(500, "internal_error", "Internal server error")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        st: AppState = request.app.state.app_state
        if not st.ready:
            return _err(503, "not_ready", "One or more pipeline steps have no available model")
        return JSONResponse(status_code=200, content={"status": "ready"})

    @app.get("/v1/usage", response_model=UsageTotalsResponse)
    async def v1_usage(request: Request) -> UsageTotalsResponse:
        ledger = request.app.state.app_state.ledger
        return UsageTotalsResponse(
            spent=float(ledger.spent),
            reserved=float(ledger.reserved),
            total=float(ledger.total_usd),
            input_tokens=ledger.input_tokens,
            output_tokens=ledger.output_tokens,
        )

    @app.post("/v1/plan", response_model=PlanResponse)
    async def v1_plan(req: PlanRequest, request: Request) -> PlanResponse:
        st: AppState = request.app.state.app_state
        if st.semaphore.locked():
            raise OverloadedError()
        async with st.semaphore:
            return await plan(st, req.scenario, req.max_cost_usd)

    return app
