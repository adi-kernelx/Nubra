from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PlanRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=4000)
    max_cost_usd: float | None = Field(default=None, gt=0)


class CitationOut(BaseModel):
    document: str
    page: int
    quote: str


class PlanItemOut(BaseModel):
    step: str
    why: str
    citations: list[CitationOut]


class NotAllowedItemOut(BaseModel):
    what: str
    alternative: str
    citations: list[CitationOut]


class OpenQuestionOut(BaseModel):
    question: str
    why_unclear: str


class StepModelOut(BaseModel):
    step: str
    model: str


class UsageOut(BaseModel):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[StepModelOut]


class PlanResponse(BaseModel):
    plan: list[PlanItemOut]
    not_allowed: list[NotAllowedItemOut]
    open_questions: list[OpenQuestionOut]
    usage: UsageOut


class ErrorBody(BaseModel):
    type: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class UsageTotalsResponse(BaseModel):
    spent: float
    reserved: float
    total: float
    input_tokens: int
    output_tokens: int


class AnalyzeOutput(BaseModel):
    actor: str
    activities: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)


class DraftCitation(BaseModel):
    id: str
    quote: str


class DraftPlanItem(BaseModel):
    step: str
    why: str
    citations: list[DraftCitation] = Field(default_factory=list)


class DraftNotAllowedItem(BaseModel):
    what: str
    alternative: str
    citations: list[DraftCitation] = Field(default_factory=list)


class DraftOutput(BaseModel):
    plan: list[DraftPlanItem] = Field(default_factory=list)
    not_allowed: list[DraftNotAllowedItem] = Field(default_factory=list)
    open_questions: list[OpenQuestionOut] = Field(default_factory=list)


class VerifyResultItem(BaseModel):
    n: int
    supported: bool


class VerifyOutput(BaseModel):
    results: list[VerifyResultItem] = Field(default_factory=list)


class OqCheckResultItem(BaseModel):
    q: int
    answered: bool
    step: str = ""
    why: str = ""
    id: str = ""
    quote: str = ""


class OqCheckOutput(BaseModel):
    results: list[OqCheckResultItem] = Field(default_factory=list)


class StepLimitsCfg(BaseModel):
    max_tokens: int
    enabled: bool = True


class StepsCfg(BaseModel):
    analyze: StepLimitsCfg
    draft: StepLimitsCfg
    oqcheck: StepLimitsCfg = Field(default_factory=lambda: StepLimitsCfg(max_tokens=1200, enabled=True))
    verify: StepLimitsCfg


class EvalWeightsCfg(BaseModel):
    key_points: float = 0.4
    citations: float = 0.2
    category: float = 0.2
    hallucination: float = 0.2


class EvalCfg(BaseModel):
    judge_chain: list[str]
    concurrency: int = 2
    max_tokens: int = 2000
    request_timeout_s: float = 240.0
    judge_timeout_s: float = 300.0
    weights: EvalWeightsCfg = Field(default_factory=EvalWeightsCfg)


class PipelineConfig(BaseModel):
    steps: StepsCfg
    context_max_chunks: int = 14
    max_in_flight: int = 64
    reliability_mode: Literal["default"] = "default"
    eval: EvalCfg | None = None
