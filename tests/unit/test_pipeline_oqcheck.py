from __future__ import annotations

import asyncio
from datetime import date
from decimal import Decimal
import json
import logging
from pathlib import Path
import pytest

from planner.api.schemas import PipelineConfig
from planner.api.state import AppState
from planner.budget.ledger import Ledger
from planner.config import ModelConfig, Settings
from planner.corpus import load_corpus
from planner.ingest.models import Chunk
from planner.llm.breaker import CircuitBreaker
from planner.llm.gateway import LLMGateway, ReliabilityConfig
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.registry import ClientPool
from planner.llm.types import Completion, Message
from planner.pipeline.orchestrator import plan
from planner.retrieval.retriever import ScoredChunk


class ScriptedAdapter:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)

    async def complete(self, messages: list[Message], max_tokens: int, json_mode: bool, timeout_s: float) -> Completion:
        _ = (messages, max_tokens, json_mode, timeout_s)
        return Completion(
            text=self.responses.pop(0),
            input_tokens=20,
            output_tokens=15,
            model_id="m1",
            latency_ms=2.0,
        )


class FakeRetriever:
    def __init__(self, initial_chunk: Chunk, oq_chunk: Chunk) -> None:
        self.initial_chunk = initial_chunk
        self.oq_chunk = oq_chunk

    def search(self, queries: list[str], as_of: date, final_k: int | None = None) -> list[ScoredChunk]:
        _ = (as_of, final_k)
        if len(queries) > 1 or "retail" in queries[0].lower():
            return [ScoredChunk(chunk=self.initial_chunk, score=1.0, reasons=["fake"])]
        return [ScoredChunk(chunk=self.oq_chunk, score=0.9, reasons=["fake"])]


def _make_state(adapter: ScriptedAdapter, retriever: FakeRetriever) -> AppState:
    cfg = ModelConfig.model_validate(
        {
            "id": "m1",
            "api": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key_env": "TEST_KEY",
            "model": "m1",
            "price_per_million_tokens": {"input": "1.0", "output": "1.0"},
            "limits": {"requests_per_minute": 1000, "tokens_per_minute": 1_000_000},
        }
    )
    ledger = Ledger(Decimal("5"))
    gw = LLMGateway(
        models={"m1": cfg},
        adapters={"m1": adapter},  # type: ignore[dict-item]
        limiters={"m1": SlidingWindowLimiter(1000, 1_000_000, model_id="m1")},
        breakers={"m1": CircuitBreaker()},
        ledger=ledger,
        retry_cfg=ReliabilityConfig(),
    )
    prompts = {
        name: Path(f"prompts/{name}.md").read_text(encoding="utf-8")
        for name in ("analyze", "draft", "oqcheck", "verify", "repair")
    }
    return AppState(
        settings=Settings(AS_OF_DATE=date(2026, 12, 9)),
        models={"m1": cfg},
        selected={"analyze": ["m1"], "draft": ["m1"], "verify": ["m1"]},
        pipeline_cfg=PipelineConfig.model_validate(
            {
                "steps": {
                    "analyze": {"max_tokens": 400},
                    "draft": {"max_tokens": 2000},
                    "oqcheck": {"max_tokens": 1200, "enabled": True},
                    "verify": {"max_tokens": 600, "enabled": True},
                }
            }
        ),
        corpus=load_corpus("config/corpus.yaml"),
        prompts=prompts,
        ledger=ledger,
        gateway=gw,
        retriever=retriever,  # type: ignore[arg-type]
        semaphore=asyncio.Semaphore(10),
        pool=ClientPool(),
        ready=True,
    )


@pytest.mark.asyncio
async def test_oqcheck_moves_answered_question_and_logs_attempts(caplog: pytest.LogCaptureFixture) -> None:
    initial = Chunk(
        chunk_id="05-p007-001",
        doc_id="05",
        document="05_NSE_2025-07-22_Annexure-1_Retail-Algo-Framework.pdf",
        page=7,
        section_path="1.1",
        text="Stock brokers shall register every algo with the Exchange before deployment.",
        source="text",
        status="in_force",
    )
    oq_chunk = Chunk(
        chunk_id="01-p004-001",
        doc_id="01",
        document="01_SEBI_2025-02-04_Retail-Algo-Participation-Circular.pdf",
        page=4,
        section_path="4.2",
        text="Stock exchanges shall have a kill switch mechanism to disable trading.",
        source="text",
        status="in_force",
    )
    analyze_resp = json.dumps({"actor": "broker", "activities": ["api"], "queries": ["retail algo"]})
    draft_resp = json.dumps(
        {
            "plan": [
                {
                    "step": "Register every algo",
                    "why": "Mandatory before deployment",
                    "citations": [{"id": "C1", "quote": "register every algo with the Exchange before deployment"}],
                }
            ],
            "not_allowed": [],
            "open_questions": [
                {"question": "Is a kill switch required?", "why_unclear": "Not shown in C1"},
                {"question": "What brokerage fee applies?", "why_unclear": "Commercial question"},
            ],
        }
    )
    oqcheck_resp = json.dumps(
        {
            "results": [
                {
                    "q": 1,
                    "answered": True,
                    "step": "Implement kill switch capability",
                    "why": "SEBI circular mandates kill switch",
                    "id": "Q1-P1",
                    "quote": "kill switch mechanism to disable trading",
                },
                {"q": 2, "answered": False},
            ]
        }
    )
    verify_resp = json.dumps({"results": [{"n": 1, "supported": True}, {"n": 2, "supported": True}]})

    state = _make_state(
        ScriptedAdapter([analyze_resp, draft_resp, oqcheck_resp, verify_resp]),
        FakeRetriever(initial, oq_chunk),
    )

    caplog.set_level(logging.INFO, logger="planner.pipeline.orchestrator")
    resp = await plan(state, "A broker offers retail algo API", 0.05)

    assert len(resp.plan) == 2
    assert any("kill switch" in p.step.lower() for p in resp.plan)
    assert resp.plan[1].citations[0].document == oq_chunk.document
    assert len(resp.open_questions) == 1
    assert "fee" in resp.open_questions[0].question.lower()

    log_records = [json.loads(r.message) for r in caplog.records if '"plan_request"' in r.message]
    assert len(log_records) == 1
    attempts = log_records[0]["attempts"]
    assert len(attempts) == 4
    assert all({"step", "model_id", "outcome", "latency_ms"} <= set(a.keys()) for a in attempts)
