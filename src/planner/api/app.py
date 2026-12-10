from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
from decimal import Decimal
import logging
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from planner.api.schemas import PlanRequest, PlanResponse, UsageTotalsResponse
from planner.api.state import AppState, build_app_state
from planner.budget.ledger import BudgetExceededError, RequestBudget
from planner.llm.types import AllModelsFailedError
from planner.pipeline.jsonparse import BadModelOutputError
from planner.pipeline.orchestrator import plan

logger = logging.getLogger(__name__)


class OverloadedError(Exception):
    pass


def _spend_headers(request: Request) -> dict[str, str]:
    req_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
    budget: RequestBudget | None = getattr(request.state, "budget", None)
    if budget is None:
        return {
            "X-Request-Id": req_id,
            "X-Cost-USD": "0",
            "X-Input-Tokens": "0",
            "X-Output-Tokens": "0",
        }
    return {
        "X-Request-Id": req_id,
        "X-Cost-USD": "0" if budget.spent == 0 else str(budget.spent),
        "X-Input-Tokens": str(budget.input_tokens),
        "X-Output-Tokens": str(budget.output_tokens),
    }


def _err(status: int, err_type: str, message: str, request: Request | None = None) -> JSONResponse:
    headers = _spend_headers(request) if request is not None else None
    return JSONResponse(status_code=status, content={"error": {"type": err_type, "message": message}}, headers=headers)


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
    async def _validation_err(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _err(400, "invalid_request", str(exc), request=request)

    @app.exception_handler(OverloadedError)
    async def _overloaded(request: Request, __: OverloadedError) -> JSONResponse:
        return _err(429, "overloaded", "Server is at maximum concurrent capacity", request=request)

    @app.exception_handler(BudgetExceededError)
    async def _budget_err(request: Request, exc: BudgetExceededError) -> JSONResponse:
        err_type = "budget_exceeded" if exc.scope == "request" else "budget_exhausted"
        return _err(402, err_type, str(exc), request=request)

    @app.exception_handler(AllModelsFailedError)
    async def _all_failed(request: Request, exc: AllModelsFailedError) -> JSONResponse:
        if exc.last_error_type in ("RateLimitedError", "RequestTooLargeError"):
            return _err(429, "rate_limited", str(exc), request=request)
        if exc.last_error_type == "ProviderTimeoutError":
            return _err(504, "timeout", str(exc), request=request)
        return _err(503, "upstream_unavailable", str(exc), request=request)

    @app.exception_handler(BadModelOutputError)
    async def _bad_output(request: Request, exc: BadModelOutputError) -> JSONResponse:
        return _err(502, "bad_model_output", str(exc), request=request)

    @app.exception_handler(TimeoutError)
    async def _timeout_err(request: Request, exc: TimeoutError) -> JSONResponse:
        return _err(504, "timeout", "Request exceeded deadline", request=request)

    @app.exception_handler(Exception)
    async def _internal_err(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return _err(500, "internal_error", "Internal server error", request=request)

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
            spent="0" if ledger.spent == 0 else str(ledger.spent),
            reserved="0" if ledger.reserved == 0 else str(ledger.reserved),
            total="0" if ledger.total_usd == 0 else str(ledger.total_usd),
            input_tokens=ledger.input_tokens,
            output_tokens=ledger.output_tokens,
        )

    @app.get("/v1/status")
    async def v1_status(request: Request) -> dict[str, object]:
        st: AppState = request.app.state.app_state
        models_status: dict[str, object] = {}
        for mid in st.models:
            breaker_state = st.gateway.breakers[mid].state
            win = await st.gateway.limiters[mid].window_counts()
            models_status[mid] = {"breaker": breaker_state, "window": win}
        return {
            "models": models_status,
            "rerank_shed": int(getattr(st.retriever, "rerank_shed_count", 0)),
        }

    @app.post("/v1/plan", response_model=PlanResponse)
    async def v1_plan(req: PlanRequest, request: Request, response: Response) -> PlanResponse:
        st: AppState = request.app.state.app_state
        req_id = uuid.uuid4().hex[:12]
        cap = Decimal(str(req.max_cost_usd)) if req.max_cost_usd is not None else st.settings.DEFAULT_MAX_COST_USD
        budget = RequestBudget(cap_usd=cap, ledger=st.ledger)
        request.state.request_id = req_id
        request.state.budget = budget

        if st.semaphore.locked():
            raise OverloadedError()
        async with st.semaphore:
            deadline = st.clock() + st.settings.REQUEST_TIMEOUT_S
            async with asyncio.timeout(max(0.001, deadline - st.clock())):
                result = await plan(
                    st,
                    req.scenario,
                    req.max_cost_usd,
                    budget=budget,
                    req_id=req_id,
                    deadline=deadline,
                )
        for k, v in _spend_headers(request).items():
            response.headers[k] = v
        return result

    return app
