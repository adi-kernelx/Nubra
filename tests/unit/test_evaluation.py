from __future__ import annotations

import asyncio
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import pytest

from planner.api.schemas import (
    CitationOut,
    NotAllowedItemOut,
    OpenQuestionOut,
    PipelineConfig,
    PlanItemOut,
    PlanResponse,
    StepModelOut,
    UsageOut,
)
from planner.api.state import AppState
from planner.budget.ledger import Ledger
from planner.config import ModelConfig, Settings
from planner.corpus import load_corpus
from planner.evaluation.metrics import (
    aggregate_metrics,
    bootstrap_mean_ci,
    build_norm_page_texts,
    category_score,
    citation_recall,
    hallucination_rate,
    key_point_recall,
    precompute_equivalent_pages,
    quality_score,
)
from planner.evaluation.runner import run_eval
from planner.ingest.models import Chunk
from planner.llm.breaker import CircuitBreaker
from planner.llm.gateway import LLMGateway, ReliabilityConfig
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.registry import ClientPool
from planner.llm.types import Completion, Message
from planner.retrieval.retriever import Retriever


def _sample_answer(docs_pages: list[tuple[str, int]] | None = None, cost: float = 0.01, latency_ms: int = 500) -> PlanResponse:
    cits = [
        CitationOut(document=f"{d}_doc.pdf", page=p, quote="verbatim quote")
        for d, p in (docs_pages or [("05", 7)])
    ]
    return PlanResponse(
        plan=[PlanItemOut(step="Do X", why="Required", citations=cits)],
        not_allowed=[NotAllowedItemOut(what="Open API", alternative="Use static IP", citations=cits[:1])],
        open_questions=[OpenQuestionOut(question="Tax rate?", why_unclear="Not in corpus")],
        usage=UsageOut(
            cost_usd=cost,
            input_tokens=100,
            output_tokens=50,
            latency_ms=latency_ms,
            models=[StepModelOut(step="draft", model="m1")],
        ),
    )


def test_metric_functions_hand_made() -> None:
    assert key_point_recall([True, False, True, True], 4) == pytest.approx(0.75)
    assert key_point_recall([], 0) == 1.0

    ans = _sample_answer([("05", 7), ("11", 42)])
    assert citation_recall(ans, [{"doc": "05", "page": 7}, {"doc": "11", "page": 42}]) == 1.0
    assert citation_recall(ans, [{"doc": "05", "page": 7}, {"doc": "03", "page": 3}]) == pytest.approx(0.5)

    assert category_score(ans, ["Open API"], [True], ["Tax?"], [False], ["10"]) == pytest.approx(0.5)
    assert category_score(ans, [], [], [], [], ["10"]) == 1.0
    assert category_score(ans, ["Open API"], [True], [], [], ["05"]) == 0.0

    # Claim 2 is supported by judge flag, but has NO citation -> must still count as unsupported
    assert hallucination_rate([True, True, False], [True, False, True]) == pytest.approx(2 / 3)
    assert hallucination_rate([], []) == 0.0

    q = quality_score(0.75, 0.5, 1.0, 0.25)
    assert q == pytest.approx(0.4 * 0.75 + 0.2 * 0.5 + 0.2 * 1.0 + 0.2 * 0.75)


def test_citation_recall_equivalent_pages_doc11_p46_matches_doc01_p3() -> None:
    corpus = load_corpus("config/corpus.yaml")
    active = {k for k in corpus if k not in ("10", "13")}
    amenders_by_doc = {k: [] for k in corpus}
    amenders_by_doc["05"] = ["08"]

    quote = "not permit open APIs and allow access only through a unique vendor client specific API key and static IP whitelisted by the broker"
    chunks = [
        Chunk(
            chunk_id="01-p003-001",
            doc_id="01",
            document=corpus["01"].cite_file,
            page=3,
            section_path="I",
            text=f"Brokers shall {quote} for retail investors.",
            source="text",
            status="in_force",
        ),
        Chunk(
            chunk_id="11-p046-001",
            doc_id="11",
            document=corpus["11"].cite_file,
            page=46,
            section_path="8.4.8",
            text=f"Trading members must {quote}.",
            source="text",
            status="in_force",
        ),
        Chunk(
            chunk_id="08-p001-001",
            doc_id="08",
            document=corpus["08"].cite_file,
            page=1,
            section_path="1",
            text="Point 5 of NNF ID table to be read as Client Direct API facility provided by Trading Member.",
            source="text",
            status="in_force",
        ),
    ]
    norm_pages = build_norm_page_texts(chunks, active)
    expected = [
        {"doc": "01", "page": 3, "quote": quote},
        {"doc": "05", "page": 2, "quote": "Point 5 of NNF ID table to be read as Client Direct API facility provided by Trading Member"},
    ]
    equiv = precompute_equivalent_pages(expected, norm_pages, active, amenders_by_doc)
    assert ("11", 46) in equiv[0]
    assert ("08", 1) in equiv[1]

    # Answer cites doc 11 p46 (same rule as expected doc 01 p3) and amending doc 08 p1 (matches doc 05 p2)
    ans = _sample_answer([("11", 46), ("08", 1)])
    assert citation_recall(ans, expected, equivalent_pages=equiv) == 1.0


def test_bootstrap_fixed_seed_and_aggregate() -> None:
    vals = [0.6, 0.8, 0.9, 1.0]
    r1 = bootstrap_mean_ci(vals, n_resamples=1000, seed=0)
    r2 = bootstrap_mean_ci(vals, n_resamples=1000, seed=0)
    assert r1 == r2
    assert r1[0] == pytest.approx(0.825)
    assert r1[1] <= r1[0] <= r1[2]

    records = [
        {
            "answer": _sample_answer(cost=0.01, latency_ms=100).model_dump(),
            "metrics": {
                "key_point_recall": 1.0,
                "citation_recall": 1.0,
                "category": 1.0,
                "unsupported_claims": 1,
                "total_claims": 4,
                "quality": 0.95,
            },
        },
        {
            "answer": _sample_answer(cost=0.03, latency_ms=300).model_dump(),
            "metrics": {
                "key_point_recall": 0.5,
                "citation_recall": 0.5,
                "category": 0.5,
                "unsupported_claims": 1,
                "total_claims": 1,
                "quality": 0.4,
            },
        },
    ]
    agg = aggregate_metrics(records)
    # Micro hallucination rate: (1 + 1) / (4 + 1) = 0.4, NOT macro (0.25 + 1.0)/2 = 0.625
    assert agg["hallucination_rate_micro"] == pytest.approx(0.4)
    assert agg["cost_usd_mean"] == pytest.approx(0.02)
    assert agg["latency_p50_ms"] == pytest.approx(200.0)


def test_aggregate_counts_plan_failures_as_zero_and_excludes_judge_failures() -> None:
    ok = {
        "answer": _sample_answer(cost=0.01, latency_ms=100).model_dump(),
        "judge_failed": False,
        "metrics": {
            "key_point_recall": 1.0,
            "citation_recall": 1.0,
            "category": 1.0,
            "unsupported_claims": 0,
            "total_claims": 2,
            "quality": 0.8,
        },
    }
    plan_failed = {"answer": None, "plan_failed": True, "judge_failed": False, "metrics": None}
    judge_failed = {
        "answer": _sample_answer(cost=0.03, latency_ms=300).model_dump(),
        "judge_failed": True,
        "metrics": None,
    }
    agg = aggregate_metrics([ok, plan_failed, judge_failed])
    assert agg["n_scenarios"] == 3
    assert agg["n_scored"] == 1
    assert agg["plan_failed"] == 1
    assert agg["judge_failed"] == 1
    assert agg["success_rate"] == pytest.approx(2 / 3, abs=1e-4)
    # quality over the scored answer plus the failed request counted as 0
    assert agg["quality_mean"] == pytest.approx(0.4)
    assert agg["key_point_recall_mean"] == pytest.approx(0.5)
    # cost and latency over every answered scenario
    assert agg["cost_usd_mean"] == pytest.approx(0.02)
    assert agg["latency_p50_ms"] == pytest.approx(200.0)


class _CountingJudgeAdapter:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages: list[Message], max_tokens: int, json_mode: bool, timeout_s: float) -> Completion:
        _ = (messages, max_tokens, json_mode, timeout_s)
        self.calls += 1
        return Completion(
            text=json.dumps(
                {
                    "key_points": [{"i": 1, "covered": True}],
                    "not_allowed_found": [],
                    "open_questions_found": [],
                    "claims": [{"n": 1, "supported": True}, {"n": 2, "supported": True}],
                }
            ),
            input_tokens=50,
            output_tokens=20,
            model_id="gemini-flash",
            latency_ms=5.0,
        )


@pytest.mark.asyncio
async def test_run_eval_cache_hit_skips_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import planner.evaluation.runner as runner_mod

    cfg = ModelConfig.model_validate(
        {
            "id": "gemini-flash",
            "api": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key_env": "TEST_KEY",
            "model": "gemini-flash",
            "price_per_million_tokens": {"input": "1.0", "output": "1.0"},
            "limits": {"requests_per_minute": 1000, "tokens_per_minute": 1_000_000},
        }
    )
    ledger = Ledger(Decimal("5"))
    judge_adapter = _CountingJudgeAdapter()
    gw = LLMGateway(
        models={"gemini-flash": cfg},
        adapters={"gemini-flash": judge_adapter},  # type: ignore[dict-item]
        limiters={"gemini-flash": SlidingWindowLimiter(1000, 1_000_000, model_id="gemini-flash")},
        breakers={"gemini-flash": CircuitBreaker()},
        ledger=ledger,
        retry_cfg=ReliabilityConfig(),
    )
    prompts = {name: Path(f"prompts/{name}.md").read_text(encoding="utf-8") for name in ("analyze", "draft", "oqcheck", "verify", "repair", "judge")}
    state = AppState(
        settings=Settings(AS_OF_DATE=date(2026, 12, 9)),
        models={"gemini-flash": cfg},
        selected={"analyze": ["gemini-flash"], "draft": ["gemini-flash"], "verify": ["gemini-flash"]},
        pipeline_cfg=PipelineConfig.model_validate(
            {
                "steps": {
                    "analyze": {"max_tokens": 400},
                    "draft": {"max_tokens": 2000},
                    "oqcheck": {"max_tokens": 1200, "enabled": True},
                    "verify": {"max_tokens": 600, "enabled": True},
                },
                "eval": {
                    "judge_chain": ["gemini-flash"],
                    "concurrency": 2,
                    "max_tokens": 2000,
                },
            }
        ),
        corpus=load_corpus("config/corpus.yaml"),
        prompts=prompts,
        ledger=ledger,
        gateway=gw,
        retriever=Retriever(),
        semaphore=asyncio.Semaphore(10),
        pool=ClientPool(),
        ready=True,
    )

    sc_file = tmp_path / "scenarios.jsonl"
    sc_file.write_text(
        json.dumps(
            {
                "id": "T01",
                "scenario": "Test scenario",
                "tags": [],
                "split": "dev",
                "key_points": ["Point 1"],
                "expected_citations": [{"doc": "05", "page": 7, "quote": "q"}],
                "expected_not_allowed": [],
                "expected_open_questions": [],
                "forbidden_docs": ["10", "13"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    pipeline_calls = 0

    async def fake_plan(st: AppState, scenario: str, max_cost: float | None = None) -> PlanResponse:
        nonlocal pipeline_calls
        _ = (st, scenario, max_cost)
        pipeline_calls += 1
        return _sample_answer([("05", 7)], cost=0.005, latency_ms=123)

    monkeypatch.setattr(runner_mod, "plan", fake_plan)

    cache_dir = tmp_path / "cache"
    reports_dir = tmp_path / "reports"
    out1 = await run_eval(sc_file, split="dev", concurrency=1, state=state, cache_dir=cache_dir, reports_dir=reports_dir)
    assert pipeline_calls == 1
    assert out1["scenarios"][0]["cached"] is False
    # Judge cost did NOT charge the main ledger
    assert state.ledger.spent == Decimal("0")

    out2 = await run_eval(sc_file, split="dev", concurrency=1, state=state, cache_dir=cache_dir, reports_dir=reports_dir)
    assert pipeline_calls == 1  # cache hit skipped pipeline!
    assert out2["scenarios"][0]["cached"] is True
    assert judge_adapter.calls == 2
    assert (reports_dir / "eval_dev.json").exists()
    assert (reports_dir / "eval_summary.csv").exists()


def test_judge_failed_excluded_from_aggregates() -> None:
    records = [
        {
            "judge_failed": False,
            "answer": _sample_answer(cost=0.01, latency_ms=200).model_dump(),
            "metrics": {
                "key_point_recall": 1.0,
                "citation_recall": 1.0,
                "category": 1.0,
                "unsupported_claims": 0,
                "total_claims": 2,
                "quality": 1.0,
            },
        },
        {
            "judge_failed": True,
            "answer": _sample_answer(cost=0.05, latency_ms=9999).model_dump(),
            "metrics": None,
        },
    ]
    agg = aggregate_metrics(records)
    assert agg["n_scenarios"] == 2
    assert agg["n_scored"] == 1
    assert agg["judge_failed"] == 1
    assert agg["quality_mean"] == pytest.approx(1.0)
    # the unjudged answer still cost money and took time, so it stays in cost and latency
    assert agg["cost_usd_mean"] == pytest.approx(0.03)
