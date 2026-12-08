from __future__ import annotations

import asyncio
from dataclasses import asdict
from decimal import Decimal
import json
import logging
from typing import TypeVar
import uuid

from pydantic import BaseModel

from planner.api.schemas import (
    AnalyzeOutput,
    DraftCitation,
    DraftOutput,
    NotAllowedItemOut,
    OqCheckOutput,
    PlanItemOut,
    PlanResponse,
    StepModelOut,
    UsageOut,
    VerifyOutput,
)
from planner.api.state import AppState
from planner.budget.ledger import BudgetExceededError, RequestBudget
from planner.corpus import active_docs
from planner.ingest.models import Chunk
from planner.llm.types import AllModelsFailedError, Completion, Message
from planner.pipeline.grounding import GroundedAnswer, GroundingReport, ground, ground_citation
from planner.pipeline.jsonparse import BadModelOutputError, ParseError, parse_json

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


async def _call_and_parse(
    state: AppState,
    step: str,
    prompt_text: str,
    max_tokens: int,
    schema: type[T],
    deadline: float,
    budget: RequestBudget,
) -> tuple[T, Completion]:
    chain = state.selected.get(step, [])
    msgs = [Message(role="user", content=prompt_text)]
    comp = await state.gateway.complete(step, chain, msgs, max_tokens, True, deadline, budget)
    try:
        return parse_json(comp.text, schema), comp
    except ParseError as exc:
        repair_prompt = (
            state.prompts["repair"]
            .replace("{error}", str(exc))
            .replace("{schema}", json.dumps(schema.model_json_schema()))
            .replace("{bad_output}", comp.text or "<empty>")
        )
        repair_msgs = [Message(role="user", content=repair_prompt)]
        comp2 = await state.gateway.complete(step, chain, repair_msgs, max_tokens, True, deadline, budget)
        try:
            return parse_json(comp2.text, schema), comp2
        except ParseError as exc2:
            raise BadModelOutputError(step, str(exc2)) from exc2


def _format_block(cid: str, ch: Chunk, state: AppState) -> str:
    meta = state.corpus[ch.doc_id]
    header = f"[{cid}] {ch.document} | p.{ch.page} | §{ch.section_path} | {meta.status} | {meta.date.isoformat()}"
    return f"{header}\n{ch.text}"


def _build_context(chunks: list[Chunk], state: AppState) -> tuple[str, dict[str, Chunk]]:
    lines: list[str] = []
    id_map: dict[str, Chunk] = {}
    for idx, ch in enumerate(chunks, start=1):
        cid = f"C{idx}"
        id_map[cid] = ch
        lines.append(_format_block(cid, ch, state))
    return "\n\n".join(lines), id_map


async def _run_oqcheck(
    state: AppState,
    grounded: GroundedAnswer,
    report: GroundingReport,
    deadline: float,
    budget: RequestBudget,
) -> tuple[GroundedAnswer, Completion | None]:
    sections: list[str] = []
    oq_id_map: dict[str, Chunk] = {}
    for q_idx, oq in enumerate(grounded.open_questions, start=1):
        hits = await asyncio.to_thread(
            state.retriever.search,
            [oq.question],
            state.settings.AS_OF_DATE,
            final_k=4,
        )
        q_blocks: list[str] = []
        for p_idx, sc in enumerate(hits, start=1):
            pid = f"Q{q_idx}-P{p_idx}"
            oq_id_map[pid] = sc.chunk
            q_blocks.append(_format_block(pid, sc.chunk, state))
        if q_blocks:
            sections.append(f"Q{q_idx}: {oq.question} (Why unclear: {oq.why_unclear})\n" + "\n\n".join(q_blocks))

    if not sections:
        return grounded, None

    oq_prompt = state.prompts["oqcheck"].replace("{items}", "\n\n---\n\n".join(sections))
    oq_out, comp = await _call_and_parse(
        state, "verify", oq_prompt, state.pipeline_cfg.steps.oqcheck.max_tokens, OqCheckOutput, deadline, budget
    )
    active = active_docs(state.settings.AS_OF_DATE, state.corpus)
    resolved: set[int] = set()
    new_plan = list(grounded.plan)
    for res in oq_out.results:
        if (
            not res.answered
            or res.q < 1
            or res.q > len(grounded.open_questions)
            or res.q in resolved
            or not res.step.strip()
        ):
            continue
        cit = ground_citation(DraftCitation(id=res.id, quote=res.quote), oq_id_map, active, report)
        if cit is None:
            continue
        new_plan.append(
            PlanItemOut(
                step=res.step.strip(),
                why=res.why.strip() or f"Confirmed in {cit.document}",
                citations=[cit],
            )
        )
        resolved.add(res.q)

    remaining_oqs = [oq for idx, oq in enumerate(grounded.open_questions, start=1) if idx not in resolved]
    return (
        GroundedAnswer(plan=new_plan, not_allowed=grounded.not_allowed, open_questions=remaining_oqs),
        comp,
    )


def _apply_verify(grounded: GroundedAnswer, verify_out: VerifyOutput) -> GroundedAnswer:
    supported_map = {r.n: r.supported for r in verify_out.results}
    idx = 0
    plan_out: list[PlanItemOut] = []
    for item in grounded.plan:
        kept = []
        for cit in item.citations:
            idx += 1
            if supported_map.get(idx, True):
                kept.append(cit)
        if kept:
            plan_out.append(PlanItemOut(step=item.step, why=item.why, citations=kept))

    na_out: list[NotAllowedItemOut] = []
    for item in grounded.not_allowed:
        kept = []
        for cit in item.citations:
            idx += 1
            if supported_map.get(idx, True):
                kept.append(cit)
        if kept:
            na_out.append(NotAllowedItemOut(what=item.what, alternative=item.alternative, citations=kept))

    return GroundedAnswer(plan=plan_out, not_allowed=na_out, open_questions=grounded.open_questions)


async def plan(state: AppState, scenario: str, max_cost_usd: float | None = None) -> PlanResponse:
    req_id = uuid.uuid4().hex[:12]
    scenario = scenario.replace("<scenario>", "").replace("</scenario>", "")
    t_start = state.clock()
    deadline = t_start + state.settings.REQUEST_TIMEOUT_S
    cap = Decimal(str(max_cost_usd)) if max_cost_usd is not None else state.settings.DEFAULT_MAX_COST_USD
    budget = RequestBudget(cap_usd=cap, ledger=state.ledger)
    timings_ms: dict[str, float] = {}
    models_used: list[StepModelOut] = []

    t0 = state.clock()
    analyze_prompt = state.prompts["analyze"].replace("{scenario}", scenario)
    analysis, c_an = await _call_and_parse(
        state, "analyze", analyze_prompt, state.pipeline_cfg.steps.analyze.max_tokens, AnalyzeOutput, deadline, budget
    )
    timings_ms["analyze"] = round((state.clock() - t0) * 1000.0, 2)
    models_used.append(StepModelOut(step="analyze", model=c_an.model_id))

    t0 = state.clock()
    queries = [scenario, *analysis.queries[:6]]
    scored = await asyncio.to_thread(state.retriever.search, queries, state.settings.AS_OF_DATE)
    selected_chunks = [sc.chunk for sc in scored[: state.pipeline_cfg.context_max_chunks]]
    timings_ms["retrieve"] = round((state.clock() - t0) * 1000.0, 2)

    context_str, id_map = _build_context(selected_chunks, state)

    t0 = state.clock()
    draft_prompt = state.prompts["draft"].replace("{context}", context_str).replace("{scenario}", scenario)
    draft_out, c_dr = await _call_and_parse(
        state, "draft", draft_prompt, state.pipeline_cfg.steps.draft.max_tokens, DraftOutput, deadline, budget
    )
    timings_ms["draft"] = round((state.clock() - t0) * 1000.0, 2)
    models_used.append(StepModelOut(step="draft", model=c_dr.model_id))

    t0 = state.clock()
    grounded, report = ground(draft_out, id_map, state.settings.AS_OF_DATE, state.corpus)
    timings_ms["ground"] = round((state.clock() - t0) * 1000.0, 2)

    if (
        state.pipeline_cfg.steps.oqcheck.enabled
        and grounded.open_questions
        and "oqcheck" in state.prompts
        and state.selected.get("verify")
    ):
        t0 = state.clock()
        try:
            grounded, c_oq = await _run_oqcheck(state, grounded, report, deadline, budget)
        except Exception as exc:
            logger.warning("oqcheck skipped request_id=%s reason=%s", req_id, exc)
            models_used.append(StepModelOut(step="oqcheck", model="skipped"))
        else:
            if c_oq is not None:
                models_used.append(StepModelOut(step="oqcheck", model=c_oq.model_id))
        timings_ms["oqcheck"] = round((state.clock() - t0) * 1000.0, 2)

    if state.pipeline_cfg.steps.verify.enabled:
        pairs: list[str] = []
        n = 0
        for item in grounded.plan:
            for cit in item.citations:
                n += 1
                pairs.append(f'{n}. Claim: "{item.step}" | Quote: "{cit.quote}"')
        for item in grounded.not_allowed:
            for cit in item.citations:
                n += 1
                pairs.append(f'{n}. Claim: "NOT ALLOWED: {item.what}" | Quote: "{cit.quote}"')

        if pairs:
            t0 = state.clock()
            verify_prompt = state.prompts["verify"].replace("{pairs}", "\n".join(pairs))
            try:
                v_out, c_vf = await _call_and_parse(
                    state, "verify", verify_prompt, state.pipeline_cfg.steps.verify.max_tokens, VerifyOutput, deadline, budget
                )
            except (AllModelsFailedError, BadModelOutputError, BudgetExceededError) as exc:
                # Degrade: keep the deterministically grounded answer rather than fail the request.
                logger.warning("verify skipped request_id=%s reason=%s", req_id, type(exc).__name__)
                models_used.append(StepModelOut(step="verify", model="skipped"))
            else:
                grounded = _apply_verify(grounded, v_out)
                models_used.append(StepModelOut(step="verify", model=c_vf.model_id))
            timings_ms["verify"] = round((state.clock() - t0) * 1000.0, 2)

    total_ms = int(round((state.clock() - t_start) * 1000.0))
    logger.info(
        json.dumps(
            {
                "event": "plan_request",
                "request_id": req_id,
                "timings_ms": timings_ms,
                "grounding": report.model_dump(),
                "attempts": [asdict(a) for a in budget.attempts],
            }
        )
    )
    return PlanResponse(
        plan=grounded.plan,
        not_allowed=grounded.not_allowed,
        open_questions=grounded.open_questions,
        usage=UsageOut(
            cost_usd=round(float(budget.spent), 6),
            input_tokens=budget.input_tokens,
            output_tokens=budget.output_tokens,
            latency_ms=total_ms,
            models=models_used,
        ),
    )
