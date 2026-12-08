from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
import pytest

from planner.api.schemas import AnalyzeOutput, PipelineConfig
from planner.api.state import AppState
from planner.budget.ledger import Ledger, RequestBudget
from planner.config import ModelConfig, Settings
from planner.corpus import load_corpus
from planner.llm.breaker import CircuitBreaker
from planner.llm.gateway import LLMGateway, ReliabilityConfig
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.registry import ClientPool
from planner.llm.types import Completion, Message
from planner.pipeline.jsonparse import BadModelOutputError, parse_json
from planner.pipeline.orchestrator import _call_and_parse
from planner.retrieval.retriever import Retriever


class ScriptedAdapter:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def complete(self, messages: list[Message], max_tokens: int, json_mode: bool, timeout_s: float) -> Completion:
        _ = (messages, max_tokens, json_mode, timeout_s)
        self.calls += 1
        return Completion(
            text=self.responses.pop(0),
            input_tokens=10,
            output_tokens=10,
            model_id="m1",
            latency_ms=1.0,
        )


def _state_with(adapter: ScriptedAdapter) -> AppState:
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
    return AppState(
        settings=Settings(),
        models={"m1": cfg},
        selected={"analyze": ["m1"], "draft": ["m1"], "verify": ["m1"]},
        pipeline_cfg=PipelineConfig.model_validate(
            {"steps": {"analyze": {"max_tokens": 400}, "draft": {"max_tokens": 2000}, "verify": {"max_tokens": 600}}}
        ),
        corpus=load_corpus("config/corpus.yaml"),
        prompts={"repair": Path("prompts/repair.md").read_text(encoding="utf-8")},
        ledger=ledger,
        gateway=gw,
        retriever=Retriever(),
        semaphore=asyncio.Semaphore(10),
        pool=ClientPool(),
        ready=True,
    )


def test_parse_json_strips_fences_and_prose() -> None:
    raw = 'Here is the result:\n```json\n{"actor": "broker", "activities": ["api"], "queries": ["q1"]}\n```\nDone.'
    parsed = parse_json(raw, AnalyzeOutput)
    assert parsed.actor == "broker"
    assert parsed.queries == ["q1"]


@pytest.mark.asyncio
async def test_repair_succeeds_after_initial_invalid_json() -> None:
    adapter = ScriptedAdapter([
        "not valid json at all",
        '{"actor": "broker", "activities": ["python api"], "queries": ["retail algo"]}',
    ])
    st = _state_with(adapter)
    rb = RequestBudget(Decimal("1"), st.ledger)
    out, comp = await _call_and_parse(st, "analyze", "test prompt", 200, AnalyzeOutput, 1e12, rb)
    assert out.actor == "broker"
    assert adapter.calls == 2
    assert comp.model_id == "m1"


@pytest.mark.asyncio
async def test_second_parse_failure_raises_bad_model_output() -> None:
    adapter = ScriptedAdapter(["{broken1", "{broken2"])
    st = _state_with(adapter)
    rb = RequestBudget(Decimal("1"), st.ledger)
    with pytest.raises(BadModelOutputError):
        await _call_and_parse(st, "analyze", "test prompt", 200, AnalyzeOutput, 1e12, rb)
    assert adapter.calls == 2
