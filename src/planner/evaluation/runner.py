from __future__ import annotations

import asyncio
from collections import Counter
import csv
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from planner.api.schemas import PlanResponse
from planner.api.state import AppState, build_app_state
from planner.budget.ledger import BudgetExceededError, Ledger, RequestBudget
from planner.corpus import active_docs, amenders_of
from planner.evaluation.judge import JudgeOutput, judge_scenario
from planner.evaluation.metrics import (
    aggregate_metrics,
    build_norm_page_texts,
    category_score,
    citation_recall,
    hallucination_rate,
    hallucination_stats,
    key_point_recall,
    precompute_equivalent_pages,
    quality_score,
)
from planner.ingest.models import Chunk
from planner.llm.types import AllModelsFailedError
from planner.config import Settings
from planner.pipeline.jsonparse import BadModelOutputError
from planner.pipeline.orchestrator import plan, plan_with_details
from planner.pipeline.stepcache import StepCache

logger = logging.getLogger(__name__)
_DEFAULT_PLAN_FN = plan


def load_scenarios(path: Path, split: str = "all") -> list[dict[str, Any]]:
    """Load scenarios from jsonl and filter by split ('all', 'dev', or 'holdout')."""
    all_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split == "all":
        return all_rows
    if split not in ("dev", "holdout"):
        raise ValueError(f"Unsupported split: {split!r}")
    return [row for row in all_rows if row.get("split") == split]


def compute_cache_key(
    scenario_text: str,
    selected_chains: dict[str, list[str]],
    prompts: dict[str, str],
    pipeline_raw: str,
) -> str:
    """Compute SHA256 cache key over scenario, selected chains, pipeline prompts, and pipeline.yaml."""
    prompt_subset = {k: prompts[k] for k in sorted(prompts) if k != "judge"}
    payload = json.dumps(
        {
            "scenario": scenario_text,
            "chains": selected_chains,
            "prompts": prompt_subset,
            "pipeline": pipeline_raw,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _format_summary_table(summary: dict[str, Any], split: str) -> str:
    headers = [
        "split",
        "n",
        "plan_fail",
        "j_fail",
        "quality (95% CI)",
        "kp_rec",
        "cit_rec",
        "cat",
        "halluc_micro",
        "cost_usd",
        "p50_ms",
        "p95_ms",
    ]
    row = [
        split,
        str(summary["n_scenarios"]),
        str(summary.get("plan_failed", 0)),
        str(summary.get("judge_failed", 0)),
        f"{summary['quality_mean']:.3f} [{summary['quality_ci_low']:.3f}, {summary['quality_ci_high']:.3f}]",
        f"{summary['key_point_recall_mean']:.3f}",
        f"{summary['citation_recall_mean']:.3f}",
        f"{summary['category_mean']:.3f}",
        f"{summary['hallucination_rate_micro']:.3f}",
        f"${summary['cost_usd_mean']:.5f}",
        f"{summary['latency_p50_ms']:.0f}",
        f"{summary['latency_p95_ms']:.0f}",
    ]
    widths = [max(len(h), len(r)) for h, r in zip(headers, row)]
    line1 = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    line2 = "-+-".join("-" * w for w in widths)
    line3 = " | ".join(r.ljust(w) for r, w in zip(row, widths))
    return f"{line1}\n{line2}\n{line3}"


def _flags_by_index(items: list[Any], idx_attr: str, val_attr: str, total: int) -> list[bool]:
    by_idx = {getattr(item, idx_attr): bool(getattr(item, val_attr)) for item in items}
    return [by_idx.get(i, False) for i in range(1, total + 1)]


async def _eval_one(
    sc: dict[str, Any],
    state: AppState,
    eval_ledger: Ledger,
    pipeline_raw: str,
    cache_dir: Path,
    sem: asyncio.Semaphore,
    judge_sem: asyncio.Semaphore,
    norm_page_texts: dict[tuple[str, int], str],
    active: set[str],
    amenders_by_doc: dict[str, list[str]],
    request_timeout_s: float,
    judge_timeout_s: float,
    step_cache: StepCache | None = None,
    use_answer_cache: bool = True,
) -> dict[str, Any]:
    equiv_pages = precompute_equivalent_pages(
        sc.get("expected_citations", []), norm_page_texts, active, amenders_by_doc
    )
    async with sem:
        key = compute_cache_key(sc["scenario"], state.selected, state.prompts, pipeline_raw)
        cache_path = cache_dir / f"{key}.json"
        if use_answer_cache and cache_path.exists():
            raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if "answer" in raw_cache:
                answer = PlanResponse.model_validate(raw_cache["answer"])
                grounding_report = raw_cache.get("grounding", {})
                pipe_attempts = raw_cache.get("attempts", [])
                step_tokens = raw_cache.get("step_tokens", {})
            else:
                answer = PlanResponse.model_validate(raw_cache)
                grounding_report = {}
                pipe_attempts = []
                step_tokens = {}
            cached = True
        else:
            try:
                if plan is _DEFAULT_PLAN_FN:
                    answer, details = await plan_with_details(
                        state,
                        sc["scenario"],
                        float(state.settings.DEFAULT_MAX_COST_USD),
                        step_cache=step_cache,
                        timeout_s=request_timeout_s,
                    )
                    grounding_report = details["grounding"]
                    pipe_attempts = details["attempts"]
                    step_tokens = details.get("step_tokens", {})
                else:
                    answer = await plan(state, sc["scenario"], float(state.settings.DEFAULT_MAX_COST_USD))
                    grounding_report = {}
                    pipe_attempts = []
                    step_tokens = {}
            except (BudgetExceededError, AllModelsFailedError, BadModelOutputError, TimeoutError) as exc:
                logger.warning("Plan failed for %s: %s", sc["id"], exc)
                return {
                    "id": sc["id"],
                    "scenario": sc["scenario"],
                    "split": sc["split"],
                    "tags": sc.get("tags", []),
                    "cached": False,
                    "draft_model": "none",
                    "judge_model": None,
                    "plan_failed": True,
                    "error": f"{type(exc).__name__}: {exc}",
                    "judge_failed": False,
                    "budget_exceeded": isinstance(exc, BudgetExceededError),
                    "grounding": {},
                    "step_tokens": {},
                    "attempts": [],
                    "answer": None,
                    "judge": None,
                    "metrics": None,
                }
            if use_answer_cache:
                cache_payload = {
                    "answer": answer.model_dump(),
                    "grounding": grounding_report,
                    "attempts": pipe_attempts,
                    "step_tokens": step_tokens,
                }
                cache_path.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")
            cached = False

        draft_model = next((m.model for m in answer.usage.models if m.step == "draft"), "none")
        eval_budget = RequestBudget(Decimal("2.0"), eval_ledger)
        try:
            async with judge_sem:
                deadline = state.clock() + judge_timeout_s
                judge_out, judge_comp, has_cit = await judge_scenario(state, eval_budget, sc, answer, deadline)
        except Exception as exc:
            logger.warning("Judge failed for %s: %s", sc["id"], exc)
            all_attempts = [
                {"step": a["step"], "model": a.get("model") or a.get("model_id", ""), "outcome": a["outcome"]}
                for a in pipe_attempts
            ] + [
                {"step": a.step, "model": a.model_id, "outcome": a.outcome}
                for a in eval_budget.attempts
            ]
            return {
                "id": sc["id"],
                "scenario": sc["scenario"],
                "split": sc["split"],
                "tags": sc.get("tags", []),
                "cached": cached,
                "draft_model": draft_model,
                "judge_model": None,
                "judge_failed": True,
                "grounding": grounding_report,
                "step_tokens": step_tokens,
                "attempts": all_attempts,
                "answer": answer.model_dump(),
                "judge": None,
                "metrics": None,
            }

        all_attempts = [
            {"step": a["step"], "model": a.get("model") or a.get("model_id", ""), "outcome": a["outcome"]}
            for a in pipe_attempts
        ] + [
            {"step": a.step, "model": a.model_id, "outcome": a.outcome}
            for a in eval_budget.attempts
        ]

        kps = sc.get("key_points", [])
        ena = sc.get("expected_not_allowed", [])
        eoq = sc.get("expected_open_questions", [])
        kp_flags = _flags_by_index(judge_out.key_points, "i", "covered", len(kps))
        na_flags = _flags_by_index(judge_out.not_allowed_found, "i", "found", len(ena))
        oq_flags = _flags_by_index(judge_out.open_questions_found, "i", "found", len(eoq))
        claim_flags = _flags_by_index(judge_out.claims, "n", "supported", len(has_cit))

        kp = key_point_recall(kp_flags, len(kps))
        cit = citation_recall(answer, sc.get("expected_citations", []), equivalent_pages=equiv_pages)
        cat = category_score(answer, ena, na_flags, eoq, oq_flags, sc.get("forbidden_docs", []))
        unsup, tot_c = hallucination_stats(claim_flags, has_cit)
        hall = hallucination_rate(claim_flags, has_cit)
        weights = state.pipeline_cfg.eval.weights if state.pipeline_cfg.eval else None
        qual = quality_score(kp, cit, cat, hall, weights)

        return {
            "id": sc["id"],
            "scenario": sc["scenario"],
            "split": sc["split"],
            "tags": sc.get("tags", []),
            "cached": cached,
            "draft_model": draft_model,
            "judge_model": judge_comp.model_id,
            "judge_failed": False,
            "grounding": grounding_report,
            "step_tokens": step_tokens,
            "attempts": all_attempts,
            "answer": answer.model_dump(),
            "judge": judge_out.model_dump(),
            "metrics": {
                "key_point_recall": round(kp, 4),
                "citation_recall": round(cit, 4),
                "category": round(cat, 4),
                "hallucination_rate": round(hall, 4),
                "unsupported_claims": unsup,
                "total_claims": tot_c,
                "quality": round(qual, 4),
            },
        }


async def run_eval(
    scenarios_path: Path = Path("eval/scenarios.jsonl"),
    selected_chains: dict[str, list[str]] | None = None,
    split: str = "all",
    concurrency: int = 2,
    state: AppState | None = None,
    cache_dir: Path = Path("data/cache/eval"),
    reports_dir: Path = Path("reports"),
    pipeline_path: Path | None = None,
    close_pool: bool | None = None,
    scenarios_override: list[dict[str, Any]] | None = None,
    step_cache: StepCache | None = None,
    write_reports: bool = True,
    use_answer_cache: bool = True,
    shared_ledger: Ledger | None = None,
) -> dict[str, Any]:
    """Run in-process evaluation over scenarios using cache for answers and a separate (or shared) Ledger for judge calls."""
    if pipeline_path is None:
        pipeline_path = Path(Settings().PIPELINE_CONFIG)
    owns_state = state is None
    if state is None:
        state = build_app_state(pipeline_path=pipeline_path, warm_retriever=True)
    if selected_chains is not None:
        state.selected = {step: [m for m in chain if m in state.models] for step, chain in selected_chains.items()}
    eval_state = replace(state, ledger=shared_ledger) if shared_ledger is not None else state

    pipeline_raw = pipeline_path.read_text(encoding="utf-8")
    scenarios = scenarios_override if scenarios_override is not None else load_scenarios(scenarios_path, split=split)
    cache_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = state.pipeline_cfg.eval
    request_timeout_s = float(eval_cfg.request_timeout_s) if eval_cfg else 240.0
    judge_timeout_s = float(eval_cfg.judge_timeout_s) if eval_cfg else 300.0

    as_of = state.settings.AS_OF_DATE
    active = active_docs(as_of, state.corpus)
    amenders_by_doc = {doc_id: amenders_of(doc_id, as_of, state.corpus) for doc_id in state.corpus}
    chunks = getattr(state.retriever, "_chunks", None)
    if chunks is None:
        chunks_path = getattr(state.retriever, "chunks_path", Path("data/processed/chunks.jsonl"))
        if Path(chunks_path).exists():
            chunks = [
                Chunk.model_validate_json(line)
                for line in Path(chunks_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            chunks = []
    norm_page_texts = build_norm_page_texts(chunks, active)

    eval_ledger = shared_ledger if shared_ledger is not None else Ledger(Decimal("50"))
    sem = asyncio.Semaphore(concurrency)
    judge_sem = asyncio.Semaphore(1)
    results = list(
        await asyncio.gather(
            *(
                _eval_one(
                    sc,
                    eval_state,
                    eval_ledger,
                    pipeline_raw,
                    cache_dir,
                    sem,
                    judge_sem,
                    norm_page_texts,
                    active,
                    amenders_by_doc,
                    request_timeout_s,
                    judge_timeout_s,
                    step_cache=step_cache,
                    use_answer_cache=use_answer_cache,
                )
                for sc in scenarios
            )
        )
    )
    summary = aggregate_metrics(results)
    splits = sorted({r["split"] for r in results})
    summary_by_split = {s: aggregate_metrics([r for r in results if r["split"] == s]) for s in splits}
    draft_model_counts = dict(Counter(r["draft_model"] for r in results))
    rate_limited_by_model = dict(
        Counter(
            att["model"]
            for r in results
            for att in r.get("attempts", [])
            if "RateLimited" in att.get("outcome", "")
        )
    )
    payload = {
        "split": split,
        "selected_chains": state.selected,
        "summary": summary,
        "summary_by_split": summary_by_split,
        "judge_cost_usd": round(float(eval_ledger.spent), 6),
        "draft_model_counts": draft_model_counts,
        "rate_limited_by_model": rate_limited_by_model,
        "scenarios": results,
    }

    if write_reports:
        (reports_dir / f"eval_{split}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        csv_path = reports_dir / "eval_summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["split", *summary.keys()])
            writer.writeheader()
            writer.writerow({"split": split, **summary})
            if len(summary_by_split) > 1:
                for s_name, s_sum in summary_by_split.items():
                    writer.writerow({"split": s_name, **s_sum})

        print(_format_summary_table(summary, split))
        if len(summary_by_split) > 1:
            for s_name, s_sum in summary_by_split.items():
                print(_format_summary_table(s_sum, s_name).splitlines()[-1])
        print("Draft calls by model:", draft_model_counts)
        print("RateLimited attempts by model:", rate_limited_by_model)

    should_close = owns_state if close_pool is None else close_pool
    if should_close:
        await state.pool.aclose()
    return payload
