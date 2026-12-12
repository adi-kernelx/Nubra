from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from planner.api.schemas import PlanResponse
from planner.api.state import AppState
from planner.budget.ledger import RequestBudget
from planner.llm.types import Completion, Message
from planner.pipeline.jsonparse import BadModelOutputError, ParseError, parse_json


class JudgeKeyPoint(BaseModel):
    i: int
    covered: bool


class JudgeFound(BaseModel):
    i: int
    found: bool


class JudgeClaim(BaseModel):
    n: int
    supported: bool


class JudgeOutput(BaseModel):
    key_points: list[JudgeKeyPoint] = Field(default_factory=list)
    not_allowed_found: list[JudgeFound] = Field(default_factory=list)
    open_questions_found: list[JudgeFound] = Field(default_factory=list)
    claims: list[JudgeClaim] = Field(default_factory=list)


def flatten_answer_and_claims(answer: PlanResponse) -> tuple[str, str, list[bool]]:
    """Flatten answer with quotes and return numbered claims text plus per-claim citation flags."""
    lines: list[str] = ["PLAN:"]
    claim_lines: list[str] = []
    has_cit: list[bool] = []
    n = 0

    for item in answer.plan:
        quotes = [f'[{c.document} p.{c.page}] "{c.quote}"' for c in item.citations]
        lines.append(f"- Step: {item.step} | Why: {item.why} | Quotes: {'; '.join(quotes) or 'NONE'}")
        n += 1
        has_cit.append(len(item.citations) > 0)
        claim_lines.append(f'{n}. Claim: "{item.step} ({item.why})" | Quotes: {"; ".join(quotes) or "NONE"}')

    lines.append("NOT_ALLOWED:")
    for item in answer.not_allowed:
        quotes = [f'[{c.document} p.{c.page}] "{c.quote}"' for c in item.citations]
        lines.append(
            f"- What: {item.what} | Alternative: {item.alternative} | Quotes: {'; '.join(quotes) or 'NONE'}"
        )
        n += 1
        has_cit.append(len(item.citations) > 0)
        claim_lines.append(
            f'{n}. Claim: "NOT ALLOWED: {item.what} -> {item.alternative}" | Quotes: {"; ".join(quotes) or "NONE"}'
        )

    lines.append("OPEN_QUESTIONS:")
    for oq in answer.open_questions:
        lines.append(f"- Question: {oq.question} | Why unclear: {oq.why_unclear}")

    return "\n".join(lines), ("\n".join(claim_lines) or "(none)"), has_cit


def _numbered_list(items: list[str]) -> str:
    if not items:
        return "(none)"
    return "\n".join(f"{idx}. {item}" for idx, item in enumerate(items, start=1))


async def judge_scenario(
    state: AppState,
    eval_budget: RequestBudget,
    scenario: dict[str, Any],
    answer: PlanResponse,
    deadline: float,
) -> tuple[JudgeOutput, Completion, list[bool]]:
    """Run ONE LLM judge call on an answer against reference expectations using an isolated eval budget."""
    eval_cfg = state.pipeline_cfg.eval
    assert eval_cfg is not None, "eval config must be defined in pipeline.yaml"
    judge_chain = [m for m in eval_cfg.judge_chain if m in state.models]
    if not judge_chain:
        raise RuntimeError(
            f"No judge model available: pipeline.yaml eval.judge_chain is {list(eval_cfg.judge_chain)}, "
            f"but the models with an API key set are {sorted(state.models)}. "
            "Point judge_chain at one of them."
        )

    flat_answer, claims_text, has_cit = flatten_answer_and_claims(answer)
    prompt = (
        state.prompts["judge"]
        .replace("{answer}", flat_answer)
        .replace("{key_points}", _numbered_list(scenario.get("key_points", [])))
        .replace("{expected_not_allowed}", _numbered_list(scenario.get("expected_not_allowed", [])))
        .replace("{expected_open_questions}", _numbered_list(scenario.get("expected_open_questions", [])))
        .replace("{claims}", claims_text)
    )
    msgs = [Message(role="user", content=prompt)]
    comp = await state.gateway.complete("judge", judge_chain, msgs, eval_cfg.max_tokens, True, deadline, eval_budget)
    try:
        return parse_json(comp.text, JudgeOutput), comp, has_cit
    except ParseError as exc:
        repair_prompt = (
            state.prompts["repair"]
            .replace("{error}", str(exc))
            .replace("{schema}", json.dumps(JudgeOutput.model_json_schema()))
            .replace("{bad_output}", comp.text or "<empty>")
        )
        repair_msgs = [Message(role="user", content=repair_prompt)]
        comp2 = await state.gateway.complete(
            "judge", judge_chain, repair_msgs, eval_cfg.max_tokens, True, deadline, eval_budget
        )
        try:
            return parse_json(comp2.text, JudgeOutput), comp2, has_cit
        except ParseError as exc2:
            raise BadModelOutputError("judge", str(exc2)) from exc2
