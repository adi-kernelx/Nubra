from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Mapping

from pydantic import BaseModel, Field


class PlanRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=4000)
    max_cost_usd: float | None = Field(default=None, gt=0)


class Citation(BaseModel):
    document: str
    page: int
    quote: str


class PlanStep(BaseModel):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str


class StepModel(BaseModel):
    step: str
    model: str


class Usage(BaseModel):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[StepModel]


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    usage: Usage


class ResponseMeta(BaseModel):
    request_id: str | None = None
    cost_usd: Decimal = Decimal("0")
    input_tokens: int = 0
    output_tokens: int = 0

    @classmethod
    def from_headers(cls, headers: Mapping[str, str]) -> ResponseMeta:
        lower = {k.lower(): v for k, v in headers.items()}
        req_id = lower.get("x-request-id") or None
        raw_cost = lower.get("x-cost-usd", "0").strip()
        try:
            cost = Decimal(raw_cost) if raw_cost else Decimal("0")
        except InvalidOperation:
            cost = Decimal("0")
        try:
            in_tok = int(lower.get("x-input-tokens", "0"))
        except ValueError:
            in_tok = 0
        try:
            out_tok = int(lower.get("x-output-tokens", "0"))
        except ValueError:
            out_tok = 0
        return cls(
            request_id=req_id,
            cost_usd=cost,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )


class PlanResult(BaseModel):
    response: PlanResponse
    meta: ResponseMeta


class HealthResponse(BaseModel):
    status: str


class UsageTotals(BaseModel):
    spent: Decimal
    reserved: Decimal
    total: Decimal
    input_tokens: int
    output_tokens: int


class ModelStatus(BaseModel):
    breaker: str
    window: dict[str, int] = Field(default_factory=dict)


class StatusResponse(BaseModel):
    models: dict[str, ModelStatus] = Field(default_factory=dict)
    rerank_shed: int = 0
