from __future__ import annotations

import asyncio
from datetime import date
from decimal import Decimal
import json
from pathlib import Path

from fastapi.testclient import TestClient

from planner.api.app import create_app
from planner.api.schemas import PipelineConfig
from planner.api.state import AppState
from planner.budget.ledger import Ledger, cost_usd
from planner.config import ModelConfig, Settings
from planner.corpus import load_corpus
from planner.ingest.models import Chunk
from planner.llm.breaker import CircuitBreaker
from planner.llm.gateway import LLMGateway, ReliabilityConfig
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.registry import ClientPool
from planner.llm.types import Completion, Message, ProviderServerError
from planner.retrieval.retriever import Retriever, ScoredChunk


class FakeStepAdapter:
    def __init__(self, model_id: str, fail: bool = False) -> None:
        self.model_id = model_id
        self.fail = fail

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int,
        json_mode: bool,
        timeout_s: float,
    ) -> Completion:
        _ = (max_tokens, json_mode, timeout_s)
        if self.fail:
            raise ProviderServerError(self.model_id, 500, "down")
        prompt = messages[0].content
        if "Extract the primary actor" in prompt:
            payload = {"actor": "stockbroker", "activities": ["retail API"], "queries": ["static IP", "retail algo"]}
            return Completion(text=json.dumps(payload), input_tokens=100, output_tokens=40, model_id=self.model_id, latency_ms=2.0)
        if "compliance planner" in prompt:
            payload = {
                "plan": [
                    {
                        "step": "Use unique API keys and static IP",
                        "why": "Required by Doc 01",
                        "citations": [{"id": "C1", "quote": "unique vendor client specific API key and static IP"}],
                    }
                ],
                "not_allowed": [],
                "open_questions": [],
            }
            return Completion(text=json.dumps(payload), input_tokens=300, output_tokens=80, model_id=self.model_id, latency_ms=3.0)
        payload = {"results": [{"n": 1, "supported": True}]}
        return Completion(text=json.dumps(payload), input_tokens=80, output_tokens=20, model_id=self.model_id, latency_ms=1.0)


class FakeRetriever(Retriever):
    def search(self, queries, as_of, final_k=None, use_dense=True, use_bm25=True, use_rerank=True, expand_amendments=True):  # type: ignore[override]
        _ = (queries, as_of, final_k, use_dense, use_bm25, use_rerank, expand_amendments)
        ch = Chunk(
            chunk_id="01-p003-001",
            doc_id="01",
            document="01_SEBI_2025-02-04_Retail-Algo-Framework.pdf",
            page=3,
            section_path="1",
            text="Brokers shall allow access only through a unique vendor client specific API key and static IP.",
            source="text",
            status="in_force",
        )
        return [ScoredChunk(chunk=ch, score=1.0, reasons=["bm25"])]


def _make_state(*, fail: bool = False, max_in_flight: int = 8, ready: bool = True) -> tuple[AppState, ModelConfig]:
    cfg = ModelConfig.model_validate(
        {
            "id": "fake-1",
            "api": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key_env": "TEST_KEY",
            "model": "fake-model",
            "price_per_million_tokens": {"input": "1.0", "output": "2.0"},
            "limits": {"requests_per_minute": 1000, "tokens_per_minute": 1_000_000},
        }
    )
    ledger = Ledger(Decimal("5"))
    gw = LLMGateway(
        models={"fake-1": cfg},
        adapters={"fake-1": FakeStepAdapter("fake-1", fail=fail)},  # type: ignore[dict-item]
        limiters={"fake-1": SlidingWindowLimiter(1000, 1_000_000, model_id="fake-1")},
        breakers={"fake-1": CircuitBreaker()},
        ledger=ledger,
        retry_cfg=ReliabilityConfig(attempts_per_model=1),
    )
    st = AppState(
        settings=Settings(AS_OF_DATE=date(2026, 12, 9)),
        models={"fake-1": cfg},
        selected={"analyze": ["fake-1"], "draft": ["fake-1"], "verify": ["fake-1"]},
        pipeline_cfg=PipelineConfig.model_validate(
            {
                "steps": {"analyze": {"max_tokens": 400}, "draft": {"max_tokens": 2000}, "verify": {"max_tokens": 600}},
                "max_in_flight": max_in_flight,
            }
        ),
        corpus=load_corpus("config/corpus.yaml"),
        prompts={
            name: Path(f"prompts/{name}.md").read_text(encoding="utf-8")
            for name in ("analyze", "draft", "verify", "repair")
        },
        ledger=ledger,
        gateway=gw,
        retriever=FakeRetriever(),
        semaphore=asyncio.Semaphore(max_in_flight),
        pool=ClientPool(),
        ready=ready,
    )
    return st, cfg


def test_api_plan_200_exact_keys_and_cost() -> None:
    st, cfg = _make_state()
    client = TestClient(create_app(st))
    resp = client.post("/v1/plan", json={"scenario": "A broker wants clients to run Python algos via API."})
    assert resp.status_code == 200
    assert resp.headers["x-request-id"]
    body = resp.json()
    assert set(body.keys()) == {"plan", "not_allowed", "open_questions", "usage"}
    assert set(body["usage"].keys()) == {"cost_usd", "input_tokens", "output_tokens", "latency_ms", "models"}

    expected_cost = (
        cost_usd(cfg, 100, 40) + cost_usd(cfg, 300, 80) + cost_usd(cfg, 80, 20)
    )
    assert Decimal(resp.headers["x-cost-usd"]) == expected_cost
    assert resp.headers["x-input-tokens"] == "480"
    assert resp.headers["x-output-tokens"] == "140"
    assert body["usage"]["cost_usd"] == round(float(expected_cost), 6)
    assert body["usage"]["input_tokens"] == 480
    assert body["usage"]["output_tokens"] == 140
    assert [m["step"] for m in body["usage"]["models"]] == ["analyze", "draft", "verify"]

    usage_resp = client.get("/v1/usage")
    assert usage_resp.status_code == 200
    usage_json = usage_resp.json()
    assert usage_json["input_tokens"] == 480
    assert isinstance(usage_json["spent"], str)
    assert isinstance(usage_json["reserved"], str)
    assert isinstance(usage_json["total"], str)
    assert usage_json["reserved"] == "0"

    status_resp = client.get("/v1/status")
    assert status_resp.status_code == 200
    status_json = status_resp.json()
    assert "fake-1" in status_json["models"]
    assert status_json["models"]["fake-1"]["breaker"] == "CLOSED"
    assert {"requests", "tokens", "rpm_cap", "tpm_cap"} <= set(status_json["models"]["fake-1"]["window"].keys())
    assert status_json["rerank_shed"] == 0


def test_api_errors_and_routes() -> None:
    st, _ = _make_state()
    client = TestClient(create_app(st))

    r_bad = client.post("/v1/plan", json={"scenario": ""})
    assert r_bad.status_code == 400
    assert set(r_bad.json().keys()) == {"error"}
    assert r_bad.json()["error"]["type"] == "invalid_request"
    assert r_bad.headers["x-request-id"]
    assert r_bad.headers["x-cost-usd"] == "0"

    r_budget = client.post("/v1/plan", json={"scenario": "Valid scenario string here", "max_cost_usd": 0.000001})
    assert r_budget.status_code == 402
    assert r_budget.json()["error"]["type"] == "budget_exceeded"
    assert r_budget.headers["x-cost-usd"] == "0"

    r_404 = client.get("/v1/unknown-route")
    assert r_404.status_code == 404
    assert r_404.json() == {"detail": "Not Found"}

    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200

    st_fail, _ = _make_state(fail=True, ready=False)
    client_fail = TestClient(create_app(st_fail))
    assert client_fail.get("/readyz").status_code == 503
    r_503 = client_fail.post("/v1/plan", json={"scenario": "Valid scenario string here"})
    assert r_503.status_code == 503
    assert r_503.json()["error"]["type"] == "upstream_unavailable"


def test_api_overloaded_returns_429() -> None:
    st, _ = _make_state(max_in_flight=1)
    # Saturate semaphore
    st.semaphore._value = 0
    client = TestClient(create_app(st))
    resp = client.post("/v1/plan", json={"scenario": "Valid scenario string here"})
    assert resp.status_code == 429
    assert resp.json()["error"]["type"] == "overloaded"
    assert resp.headers["x-cost-usd"] == "0"
    assert resp.headers["x-input-tokens"] == "0"
    assert resp.headers["x-output-tokens"] == "0"


def test_api_402_after_analyze_reports_committed_spend_in_headers() -> None:
    st, cfg = _make_state()
    client = TestClient(create_app(st))
    # Analyze actual cost = 100*1/1e6 + 40*2/1e6 = 0.000180.
    # Analyze worst reserve = (~700 + 400)*2/1e6 <= 0.002; draft worst reserve = (~500 + 2000)*2/1e6 > 0.004.
    # Setting max_cost_usd=0.003 allows analyze to succeed and commit, then fails on draft with 402.
    resp = client.post(
        "/v1/plan",
        json={"scenario": "A stockbroker wants retail algo Python API strategies.", "max_cost_usd": 0.003},
    )
    assert resp.status_code == 402
    assert set(resp.json().keys()) == {"error"}
    assert set(resp.json()["error"].keys()) == {"type", "message"}
    assert resp.json()["error"]["type"] == "budget_exceeded"

    expected_analyze_cost = cost_usd(cfg, 100, 40)
    hdr_cost = Decimal(resp.headers["x-cost-usd"])
    assert hdr_cost > 0
    assert hdr_cost == expected_analyze_cost
    assert resp.headers["x-input-tokens"] == "100"
    assert resp.headers["x-output-tokens"] == "40"

    usage = client.get("/v1/usage").json()
    assert Decimal(usage["spent"]) == hdr_cost
    assert usage["reserved"] == "0"
    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 40


def test_api_deadline_enforced_returns_504_within_deadline() -> None:
    import time

    class SlowAdapter(FakeStepAdapter):
        async def complete(self, messages, max_tokens, json_mode, timeout_s):
            await asyncio.sleep(2.0)
            return await super().complete(messages, max_tokens, json_mode, timeout_s)

    st, _ = _make_state()
    st.settings = Settings(AS_OF_DATE=date(2026, 12, 9), REQUEST_TIMEOUT_S=0.15)
    st.gateway.adapters["fake-1"] = SlowAdapter("fake-1")  # type: ignore[assignment]
    client = TestClient(create_app(st))

    t0 = time.perf_counter()
    resp = client.post("/v1/plan", json={"scenario": "A stockbroker wants retail algo Python API strategies."})
    elapsed = time.perf_counter() - t0

    assert resp.status_code == 504
    assert resp.json()["error"]["type"] == "timeout"
    assert elapsed < 0.65
    assert resp.headers["x-request-id"]
    assert client.get("/v1/usage").json()["reserved"] == "0"
