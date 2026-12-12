from __future__ import annotations

import asyncio
from datetime import date
from decimal import Decimal
import json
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
from planner.pipeline.orchestrator import plan_with_details
from planner.retrieval.retriever import ScoredChunk


class _SeqAdapter:
    def __init__(self, model_id: str, responses: list[str]) -> None:
        self.model_id = model_id
        self.responses = list(responses)
        self.calls = 0

    async def complete(self, messages: list[Message], max_tokens: int, json_mode: bool, timeout_s: float) -> Completion:
        _ = (messages, max_tokens, json_mode, timeout_s)
        self.calls += 1
        return Completion(
            text=self.responses.pop(0),
            input_tokens=15,
            output_tokens=10,
            model_id=self.model_id,
            latency_ms=1.0,
        )


class _OneChunkRetriever:
    def __init__(self, chunk: Chunk) -> None:
        self.chunk = chunk

    def search(self, queries: list[str], as_of: date, final_k: int | None = None) -> list[ScoredChunk]:
        _ = (queries, as_of, final_k)
        return [ScoredChunk(chunk=self.chunk, score=1.0, reasons=["fake"])]


def _model_cfg(mid: str) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "id": mid,
            "api": "openai",
            "base_url": f"https://{mid}.example.com/v1",
            "api_key_env": "TEST_KEY",
            "model": mid,
            "price_per_million_tokens": {"input": "1.0", "output": "1.0"},
            "limits": {"requests_per_minute": 1000, "tokens_per_minute": 1_000_000},
        }
    )


def _state_with(a_adapter: _SeqAdapter, b_adapter: _SeqAdapter, chunk: Chunk) -> AppState:
    models = {"A": _model_cfg("A"), "B": _model_cfg("B")}
    ledger = Ledger(Decimal("5"))
    gw = LLMGateway(
        models=models,
        adapters={"A": a_adapter, "B": b_adapter},  # type: ignore[dict-item]
        limiters={k: SlidingWindowLimiter(1000, 1_000_000, model_id=k) for k in models},
        breakers={k: CircuitBreaker() for k in models},
        ledger=ledger,
        retry_cfg=ReliabilityConfig(),
    )
    prompts = {
        name: Path(f"prompts/{name}.md").read_text(encoding="utf-8")
        for name in ("analyze", "draft", "oqcheck", "verify", "repair")
    }
    return AppState(
        settings=Settings(AS_OF_DATE=date(2026, 12, 9)),
        models=models,
        selected={"analyze": ["A"], "draft": ["A", "B"], "verify": ["B"]},
        pipeline_cfg=PipelineConfig.model_validate(
            {
                "steps": {
                    "analyze": {"max_tokens": 400},
                    "draft": {"max_tokens": 2000},
                    "oqcheck": {"max_tokens": 1200, "enabled": False},
                    "verify": {"max_tokens": 600, "enabled": False},
                }
            }
        ),
        corpus=load_corpus("config/corpus.yaml"),
        prompts=prompts,
        ledger=ledger,
        gateway=gw,
        retriever=_OneChunkRetriever(chunk),  # type: ignore[arg-type]
        semaphore=asyncio.Semaphore(10),
        pool=ClientPool(),
        ready=True,
    )


@pytest.mark.asyncio
async def test_empty_draft_falls_back_from_model_a_to_b() -> None:
    chunk = Chunk(
        chunk_id="05-p007-001",
        doc_id="05",
        document="05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf",
        page=7,
        section_path="7.1",
        text="Trading members shall register every algo strategy before deployment.",
        source="text",
        status="in_force",
    )
    analyze_json = json.dumps({"actor": "broker", "activities": ["deploy algo"], "queries": ["register algo"]})
    empty_draft = json.dumps({"plan": [], "not_allowed": [], "open_questions": []})
    good_draft = json.dumps(
        {
            "plan": [
                {
                    "step": "Register every algo strategy",
                    "why": "Required prior to deployment",
                    "citations": [{"id": "C1", "quote": "register every algo strategy before deployment"}],
                }
            ],
            "not_allowed": [],
            "open_questions": [],
        }
    )
    a = _SeqAdapter("A", [analyze_json, empty_draft])
    b = _SeqAdapter("B", [good_draft])
    state = _state_with(a, b, chunk)

    resp, details = await plan_with_details(state, "Broker deploying retail algo", 0.05)
    assert len(resp.plan) == 1
    draft_models = [m.model for m in resp.usage.models if m.step == "draft"]
    assert draft_models == ["B"]
    assert any(att["model"] == "A" and att["outcome"] == "empty_output" for att in details["attempts"])


@pytest.mark.asyncio
async def test_all_empty_drafts_return_default_open_question() -> None:
    chunk = Chunk(
        chunk_id="05-p007-001",
        doc_id="05",
        document="05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf",
        page=7,
        section_path="7.1",
        text="Trading members shall register every algo strategy before deployment.",
        source="text",
        status="in_force",
    )
    analyze_json = json.dumps({"actor": "broker", "activities": ["deploy algo"], "queries": ["register algo"]})
    empty_draft = json.dumps({"plan": [], "not_allowed": [], "open_questions": []})
    a = _SeqAdapter("A", [analyze_json, empty_draft])
    b = _SeqAdapter("B", [empty_draft])
    state = _state_with(a, b, chunk)

    resp, details = await plan_with_details(state, "Broker deploying retail algo", 0.05)
    assert resp.plan == []
    assert resp.not_allowed == []
    assert len(resp.open_questions) == 1
    assert resp.open_questions[0].question == "The provided documents did not yield an answer for this scenario."
    assert sum(1 for att in details["attempts"] if att["outcome"] == "empty_output") == 2


@pytest.mark.asyncio
async def test_malformed_draft_after_repair_falls_back_to_next_model() -> None:
    chunk = Chunk(
        chunk_id="05-p007-001",
        doc_id="05",
        document="05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf",
        page=7,
        section_path="7.1",
        text="Trading members shall register every algo strategy before deployment.",
        source="text",
        status="in_force",
    )
    analyze_json = json.dumps({"actor": "broker", "activities": ["deploy algo"], "queries": ["register algo"]})
    malformed = json.dumps({"plan": ["step text", "why"], "not_allowed": [], "open_questions": []})
    good_draft = json.dumps(
        {
            "plan": [
                {
                    "step": "Register every algo strategy",
                    "why": "Required prior to deployment",
                    "citations": [{"id": "C1", "quote": "register every algo strategy before deployment"}],
                }
            ],
            "not_allowed": [],
            "open_questions": [],
        }
    )
    a = _SeqAdapter("A", [analyze_json, malformed, malformed])  # draft + repair both malformed
    b = _SeqAdapter("B", [good_draft])
    state = _state_with(a, b, chunk)

    resp, details = await plan_with_details(state, "Broker deploying retail algo", 0.05)
    assert len(resp.plan) == 1
    assert [m.model for m in resp.usage.models if m.step == "draft"] == ["B"]
    assert any(att["model"] == "A" and att["outcome"] == "bad_output" for att in details["attempts"])
