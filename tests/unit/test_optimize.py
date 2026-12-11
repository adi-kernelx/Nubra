from __future__ import annotations

import asyncio
import csv
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import pytest
from typer.testing import CliRunner
import yaml

from planner.api.schemas import PipelineConfig
from planner.api.state import AppState
from planner.budget.ledger import Ledger
from planner.cli import app
from planner.config import ModelConfig, Settings
from planner.corpus import load_corpus
from planner.ingest.models import Chunk
from planner.llm.breaker import CircuitBreaker
from planner.llm.gateway import LLMGateway, ReliabilityConfig
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.registry import ClientPool
from planner.llm.types import Completion, Message
from planner.optimize.search import (
    CSV_COLUMNS,
    DEFAULT_STEP_TOKENS,
    EvalResult,
    est_combo_cost,
    order_representative_scenarios,
    run_search,
)
from planner.pipeline.orchestrator import plan_with_details
from planner.pipeline.stepcache import StepCache
from planner.retrieval.retriever import ScoredChunk


def _make_model(mid: str, inp: str, out: str, tpm: int = 100_000) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "id": mid,
            "api": "openai",
            "base_url": f"https://{mid}.example.com/v1",
            "api_key_env": "TEST_KEY",
            "model": mid,
            "price_per_million_tokens": {"input": inp, "output": out},
            "limits": {"requests_per_minute": 1000, "tokens_per_minute": tpm},
        }
    )


def _four_models() -> dict[str, ModelConfig]:
    return {
        "m1": _make_model("m1", "0.10", "0.20"),
        "m2": _make_model("m2", "0.50", "1.00"),
        "m3": _make_model("m3", "1.50", "3.00"),
        "m4": _make_model("m4", "5.00", "10.00"),
    }


def _scenarios(n: int = 18) -> list[dict[str, str]]:
    return [{"id": f"S{i:02d}"} for i in range(1, n + 1)]


@pytest.mark.asyncio
async def test_step_cache_hits_charge_budget_without_llm_call(tmp_path: Path) -> None:
    calls = 0

    class _CountingAdapter:
        async def complete(self, messages: list[Message], max_tokens: int, json_mode: bool, timeout_s: float) -> Completion:
            nonlocal calls
            _ = (max_tokens, json_mode, timeout_s)
            calls += 1
            p = messages[0].content
            if "Extract the primary actor" in p:
                txt = json.dumps({"actor": "broker", "activities": ["api"], "queries": ["api"]})
            elif "ACTIVITIES:" in p:
                txt = json.dumps(
                    {
                        "plan": [{"step": "Use API", "why": "Mandatory", "citations": [{"id": "C1", "quote": "unique key"}]}],
                        "not_allowed": [],
                        "open_questions": [],
                    }
                )
            else:
                txt = json.dumps({"results": [{"n": 1, "supported": True}]})
            return Completion(text=txt, input_tokens=200, output_tokens=100, model_id="m1", latency_ms=2.0)

    class _FakeRet:
        def search(self, queries: list[str], as_of: date, final_k: int | None = None) -> list[ScoredChunk]:
            _ = (queries, as_of, final_k)
            return [
                ScoredChunk(
                    chunk=Chunk(
                        chunk_id="01-p003-001",
                        doc_id="01",
                        document="01_SEBI_2025-02-04_Retail-Algo-Framework.pdf",
                        page=3,
                        section_path="1",
                        text="Brokers must issue a unique key for API clients.",
                        source="text",
                        status="in_force",
                    ),
                    score=1.0,
                    reasons=["fake"],
                )
            ]

    cfg = _make_model("m1", "10.0", "20.0")
    ledger = Ledger(Decimal("5"))
    gw = LLMGateway(
        models={"m1": cfg},
        adapters={"m1": _CountingAdapter()},  # type: ignore[dict-item]
        limiters={"m1": SlidingWindowLimiter(1000, 1_000_000, model_id="m1")},
        breakers={"m1": CircuitBreaker()},
        ledger=ledger,
        retry_cfg=ReliabilityConfig(),
    )
    prompts = {name: Path(f"prompts/{name}.md").read_text(encoding="utf-8") for name in ("analyze", "draft", "oqcheck", "verify", "repair")}
    state = AppState(
        settings=Settings(AS_OF_DATE=date(2026, 12, 9)),
        models={"m1": cfg},
        selected={"analyze": ["m1"], "draft": ["m1"], "verify": ["m1"]},
        pipeline_cfg=PipelineConfig.model_validate(
            {
                "steps": {
                    "analyze": {"max_tokens": 400},
                    "draft": {"max_tokens": 1800},
                    "oqcheck": {"max_tokens": 1200, "enabled": False},
                    "verify": {"max_tokens": 600, "enabled": True},
                }
            }
        ),
        corpus=load_corpus("config/corpus.yaml"),
        prompts=prompts,
        ledger=ledger,
        gateway=gw,
        retriever=_FakeRet(),  # type: ignore[arg-type]
        semaphore=asyncio.Semaphore(10),
        pool=ClientPool(),
        ready=True,
    )
    scache = StepCache(cache_dir=tmp_path / "steps")
    resp1, det1 = await plan_with_details(state, "Broker python API", 0.5, step_cache=scache)
    assert calls == 3
    resp2, det2 = await plan_with_details(state, "Broker python API", 0.5, step_cache=scache)
    assert calls == 3  # zero extra adapter calls!
    assert resp2.usage.cost_usd == resp1.usage.cost_usd
    assert all(a["outcome"] == "cache_hit" for a in det2["attempts"])
    assert len(det2["attempts"]) == 3


@pytest.mark.asyncio
async def test_search_finds_cheapest_passing_combo_and_writes_outputs(tmp_path: Path) -> None:
    models = _four_models()
    scenarios = _scenarios(18)

    # Synthetic quality: draft>=m2 and analyze>=m2 passes (>=0.82); baseline is m3 for all steps
    def fake_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = cap
        score = {"m1": 0.40, "m2": 0.84, "m3": 0.88, "m4": 0.92}
        q = min(score[combo["analyze"]], score[combo["draft"]])
        if combo["verify"] == "m1":
            q = min(q, 0.78)  # fails 0.80 bar at verify=m1, survives screen (0.78 >= 0.70)
        cpa = float(est_combo_cost(combo, models, DEFAULT_STEP_TOKENS))
        return EvalResult(q, q - 0.04, q + 0.04, 0.02, cpa, 500.0, 900.0, len(sids), True)

    sel_out = tmp_path / "selected.yaml"
    csv_out = tmp_path / "optimize.csv"
    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=Decimal("5.0"),
        evaluate=fake_eval,
        baseline={"analyze": "m3", "draft": "m3", "verify": "m3"},
        selected_in_path=None,
        selected_out_path=sel_out,
        csv_out_path=csv_out,
        as_of_date=date(2026, 12, 10),
    )

    assert res.status == "pass"
    # Cheapest passing combo is analyze=m2, draft=m2, verify=m2
    assert res.chosen_combo == {"analyze": "m2", "draft": "m2", "verify": "m2"}
    assert res.brute_force_evals == 4**3 * 18
    assert res.brute_force_evals / res.scenarios_evaluated >= 3.0
    assert any(r["status"] == "pruned_by_cost" for r in res.rows)

    sel_text = sel_out.read_text(encoding="utf-8")
    assert "# status: pass" in sel_text
    assert "# min_quality: 0.80" in sel_text
    parsed_sel = yaml.safe_load(sel_text)
    assert parsed_sel["analyze"][0] == "m2"
    assert parsed_sel["draft"][0] == "m2"
    assert parsed_sel["verify"][0] == "m2"

    with csv_out.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        assert header == CSV_COLUMNS


@pytest.mark.asyncio
async def test_search_respects_tiny_budget_and_never_exceeds(tmp_path: Path) -> None:
    models = _four_models()
    scenarios = _scenarios(18)
    budget = Decimal("0.04")
    observed_projected_plus_spent: list[Decimal] = []
    running_spent = Decimal("0")

    def fake_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        nonlocal running_spent
        _ = cap
        cpa = est_combo_cost(combo, models, DEFAULT_STEP_TOKENS)
        proj = Decimal(len(sids)) * cpa * Decimal("1.3")
        observed_projected_plus_spent.append(running_spent + proj)
        running_spent += cpa * Decimal(len(sids))
        return EvalResult(0.85, 0.80, 0.90, 0.01, float(cpa), 300.0, 600.0, len(sids), True)

    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=budget,
        evaluate=fake_eval,
        baseline={"analyze": "m1", "draft": "m1", "verify": "m1"},
        selected_in_path=None,
        selected_out_path=tmp_path / "selected.yaml",
        csv_out_path=tmp_path / "optimize.csv",
    )

    assert res.total_spent_usd <= budget
    assert all(val <= budget for val in observed_projected_plus_spent)
    assert any(r["status"] == "skipped_budget" for r in res.rows)


@pytest.mark.asyncio
async def test_search_infeasible_writes_best_and_cli_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = _four_models()
    scenarios = _scenarios(12)

    def fake_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = cap
        q = 0.72 if combo["draft"] == "m4" else 0.55
        cpa = float(est_combo_cost(combo, models, DEFAULT_STEP_TOKENS))
        return EvalResult(q, q - 0.05, q + 0.05, 0.05, cpa, 400.0, 800.0, len(sids), True)

    sel_out = tmp_path / "selected.yaml"
    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.85,
        budget_usd=Decimal("5.0"),
        evaluate=fake_eval,
        baseline={"analyze": "m4", "draft": "m4", "verify": "m4"},
        selected_in_path=None,
        selected_out_path=sel_out,
        csv_out_path=tmp_path / "optimize.csv",
    )
    assert res.status == "infeasible"
    assert res.chosen_combo["draft"] == "m4"
    assert "# status: infeasible" in sel_out.read_text(encoding="utf-8")


def test_optimize_cli_exits_2_when_infeasible(monkeypatch: pytest.MonkeyPatch) -> None:
    import planner.cli as cli_mod

    async def fake_cli_infeasible(**_: object) -> object:
        import typer

        typer.echo("INFEASIBLE", err=True)
        raise typer.Exit(code=2)

    monkeypatch.setattr(cli_mod, "run_optimize_cli", fake_cli_infeasible)
    runner = CliRunner()
    cli_res = runner.invoke(app, ["optimize", "--min-quality", "0.95"])
    assert cli_res.exit_code == 2


@pytest.mark.asyncio
async def test_search_accepts_fifth_model_and_rejects_incomplete_pass(tmp_path: Path) -> None:
    models = _four_models()
    models["m5"] = _make_model("m5", "0.30", "0.60")
    scenarios = _scenarios(12)
    seen_draft_models: set[str] = set()

    def fake_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = cap
        seen_draft_models.add(combo["draft"])
        cpa = float(est_combo_cost(combo, models, DEFAULT_STEP_TOKENS))
        # m1 on draft is incomplete even though quality=0.95; must NEVER pass!
        if combo["draft"] == "m1":
            return EvalResult(0.95, 0.90, 0.99, 0.0, cpa, 100.0, 200.0, max(1, len(sids) - 1), False)
        # m5 is cheaper than m2/m3/m4 and passes completely when analyze/draft/verify are >= m5
        if combo["analyze"] == "m1" or combo["verify"] == "m1":
            return EvalResult(0.75, 0.70, 0.80, 0.02, cpa, 250.0, 500.0, len(sids), True)
        if combo["analyze"] == "m5" and combo["draft"] == "m5" and combo["verify"] == "m5":
            return EvalResult(0.85, 0.80, 0.90, 0.01, cpa, 200.0, 400.0, len(sids), True)
        return EvalResult(0.82, 0.78, 0.86, 0.02, cpa, 250.0, 500.0, len(sids), True)

    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=Decimal("5.0"),
        evaluate=fake_eval,
        baseline={"analyze": "m3", "draft": "m3", "verify": "m3"},
        selected_in_path=None,
        selected_out_path=tmp_path / "selected.yaml",
        csv_out_path=tmp_path / "optimize.csv",
    )

    assert "m5" in seen_draft_models
    assert res.status == "pass"
    assert res.chosen_combo == {"analyze": "m5", "draft": "m5", "verify": "m5"}
    assert any(r["status"] == "incomplete" for r in res.rows)


@pytest.mark.asyncio
async def test_hard_budget_cap_overspending_evaluator_marked_incomplete(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    models = _four_models()
    scenarios = _scenarios(10)
    budget = Decimal("0.20")

    # Evaluator ignores budget_cap_usd and tries to spend 2x its cap!
    def rogue_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = combo
        twice_per_item = float((cap * Decimal("2")) / Decimal(len(sids)))
        return EvalResult(0.95, 0.90, 0.99, 0.0, twice_per_item, 100.0, 200.0, len(sids), True)

    caplog.set_level("ERROR", logger="planner.optimize.search")
    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=budget,
        evaluate=rogue_eval,
        baseline={"analyze": "m1", "draft": "m1", "verify": "m1"},
        selected_in_path=None,
        selected_out_path=tmp_path / "selected.yaml",
        csv_out_path=tmp_path / "optimize.csv",
    )

    assert res.total_spent_usd <= budget
    assert any("exceeded projected cap" in r.message for r in caplog.records)
    assert res.status == "infeasible"
    assert any(r["status"] == "incomplete" for r in res.rows)


def test_representative_subsets_deterministic_and_cover_tags() -> None:
    scenarios = [{"id": f"S{i:02d}", "tags": []} for i in range(1, 19)]
    scenarios[10]["tags"] = ["not_allowed"]
    scenarios[14]["tags"] = ["unsettled"]
    scenarios[17]["tags"] = ["amended"]

    run1 = order_representative_scenarios(scenarios, seed=7)
    run2 = order_representative_scenarios(scenarios, seed=7)
    diff_seed = order_representative_scenarios(scenarios, seed=99)
    assert run1 == run2
    assert run1 != diff_seed

    by_id = {s["id"]: set(s["tags"]) for s in scenarios}
    sub6 = run1[:6]
    sub12 = run1[:12]
    assert any("not_allowed" in by_id[sid] for sid in sub6)
    assert any("unsettled" in by_id[sid] for sid in sub6)
    assert any("amended" in by_id[sid] for sid in sub6)
    assert set(sub6).issubset(set(sub12))


@pytest.mark.asyncio
async def test_search_max_evals_stops_with_skipped_limit(tmp_path: Path) -> None:
    models = _four_models()
    scenarios = _scenarios(12)

    def fake_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = cap
        cpa = float(est_combo_cost(combo, models, DEFAULT_STEP_TOKENS))
        return EvalResult(0.85, 0.80, 0.90, 0.01, cpa, 200.0, 400.0, len(sids), True)

    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=Decimal("5.0"),
        evaluate=fake_eval,
        baseline={"analyze": "m1", "draft": "m1", "verify": "m1"},
        selected_in_path=None,
        selected_out_path=tmp_path / "selected.yaml",
        csv_out_path=tmp_path / "optimize.csv",
        screen_n=4,
        rungs=[4, 8],
        max_evals=10,
    )

    assert res.scenarios_evaluated <= 16  # stopped starting new evals once >= 10
    assert any(r["status"] == "skipped_limit" for r in res.rows)


@pytest.mark.asyncio
async def test_draft_ineligible_models_excluded_and_never_baseline(tmp_path: Path) -> None:
    models = {
        "small-8k": _make_model("small-8k", "0.10", "0.20", tpm=8000),
        "big-250k": _make_model("big-250k", "0.30", "0.60", tpm=250_000),
    }
    scenarios = _scenarios(8)
    step_toks = {
        "analyze": (1500.0, 1000.0),
        "draft": (5800.0, 1800.0),  # 7600 > 8000*0.9=7200 -> small-8k ineligible for draft
        "verify": (1800.0, 1200.0),
    }
    sel_in = tmp_path / "selected_in.yaml"
    sel_in.write_text(
        yaml.safe_dump({"analyze": ["small-8k"], "draft": ["small-8k", "big-250k"], "verify": ["small-8k"]}),
        encoding="utf-8",
    )
    seen_drafts: list[str] = []

    def fake_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = cap
        seen_drafts.append(combo["draft"])
        return EvalResult(0.85, 0.80, 0.90, 0.01, 0.002, 100.0, 200.0, len(sids), True)

    sel_out = tmp_path / "selected_out.yaml"
    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=Decimal("5.0"),
        evaluate=fake_eval,
        selected_in_path=sel_in,
        selected_out_path=sel_out,
        csv_out_path=tmp_path / "opt.csv",
        step_tokens=step_toks,
        screen_n=4,
        rungs=[4, 8],
    )

    assert res.status == "pass"
    assert all(d == "big-250k" for d in seen_drafts)
    assert res.chosen_combo["draft"] == "big-250k"
    assert res.selected_chains["draft"] == ["big-250k"]  # fallback chain contains ONLY fitting models!
    assert any(r["status"] == "skipped_tpm" and r["draft"] == "small-8k" for r in res.rows)


@pytest.mark.asyncio
async def test_incomplete_baseline_rescreens_against_best_complete_and_advances(tmp_path: Path) -> None:
    models = {
        "m_bad": _make_model("m_bad", "0.10", "0.20", tpm=100_000),
        "m_good": _make_model("m_good", "0.20", "0.40", tpm=100_000),
        "m_fast": _make_model("m_fast", "0.15", "0.30", tpm=100_000),
    }
    scenarios = _scenarios(12)

    def fake_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = cap
        # Baseline draft=m_bad always incomplete!
        if combo["draft"] == "m_bad":
            return EvalResult(0.0, 0.0, 0.0, 0.0, 0.001, 100.0, 200.0, len(sids), False)
        q = 0.84 if combo["analyze"] in ("m_good", "m_fast") else 0.65
        return EvalResult(q, q - 0.04, q + 0.04, 0.02, 0.002, 100.0, 200.0, len(sids), True)

    sel_out = tmp_path / "selected.yaml"
    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=Decimal("5.0"),
        evaluate=fake_eval,
        baseline={"analyze": "m_bad", "draft": "m_bad", "verify": "m_bad"},
        selected_in_path=None,
        selected_out_path=sel_out,
        csv_out_path=tmp_path / "opt.csv",
        screen_n=4,
        rungs=[4, 8],
    )

    assert res.status == "pass"
    assert res.chosen_combo["draft"] != "m_bad"
    assert res.best_n == 12
    assert any(r["phase"] == "halving" and r["n_scenarios"] == 12 and r["status"] == "pass" for r in res.rows)


@pytest.mark.asyncio
async def test_infeasible_picks_best_complete_prefers_largest_n_and_builds_fitting_fallbacks(tmp_path: Path) -> None:
    models = {
        "cheap-fit": _make_model("cheap-fit", "0.10", "0.20", tpm=100_000),
        "mid-fit": _make_model("mid-fit", "0.50", "1.00", tpm=100_000),
        "best-fit": _make_model("best-fit", "1.00", "2.00", tpm=100_000),
        "no-draft-fit": _make_model("no-draft-fit", "0.05", "0.10", tpm=8000),
    }
    step_toks = {
        "analyze": (1000.0, 1000.0),
        "draft": (5800.0, 1800.0),  # no-draft-fit excluded from draft
        "verify": (1000.0, 1200.0),
    }
    scenarios = _scenarios(12)

    def fake_eval(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = cap
        n = len(sids)
        cpa = float(est_combo_cost(combo, models, step_toks))
        # Complete scores stay below 0.80 bar: best-fit reaches 0.74 at n=12; mid-fit reaches 0.76 at n=4 then incomplete at n=8
        if combo["draft"] == "mid-fit" and n > 4:
            return EvalResult(0.40, 0.30, 0.50, 0.1, cpa, 100.0, 200.0, n, False)
        q_map = {"cheap-fit": 0.68, "mid-fit": 0.76, "best-fit": 0.74}
        q = q_map.get(combo["draft"], 0.68)
        return EvalResult(q, q - 0.05, q + 0.05, 0.02, cpa, 100.0, 200.0, n, True)

    sel_out = tmp_path / "selected.yaml"
    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=Decimal("5.0"),
        evaluate=fake_eval,
        baseline={"analyze": "cheap-fit", "draft": "best-fit", "verify": "cheap-fit"},
        selected_in_path=None,
        selected_out_path=sel_out,
        csv_out_path=tmp_path / "opt.csv",
        step_tokens=step_toks,
        screen_n=4,
        rungs=[4, 8],
    )

    assert res.status == "infeasible"
    assert res.best_n == 12
    assert res.chosen_combo["draft"] == "best-fit"
    assert res.best_quality == pytest.approx(0.74)
    assert "no-draft-fit" not in res.selected_chains["draft"]
    assert res.selected_chains["draft"][0] == "best-fit"
    # Screen quality ordering on draft fallbacks: mid-fit (0.76) before cheap-fit (0.68)
    assert res.selected_chains["draft"] == ["best-fit", "mid-fit", "cheap-fit"]
    txt = sel_out.read_text(encoding="utf-8")
    assert "# status: infeasible" in txt
    assert "# n: 12" in txt
    assert "# ci_95: [0.6900, 0.7900]" in txt


@pytest.mark.asyncio
async def test_no_complete_result_leaves_selected_yaml_untouched(tmp_path: Path) -> None:
    models = _four_models()
    scenarios = _scenarios(8)
    sel_out = tmp_path / "selected.yaml"
    original_content = "# existing good config\nanalyze:\n  - m1\ndraft:\n  - m2\nverify:\n  - m1\n"
    sel_out.write_text(original_content, encoding="utf-8")

    def always_incomplete(combo: dict[str, str], sids: list[str], cap: Decimal) -> EvalResult:
        _ = (combo, cap)
        return EvalResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len(sids), False)

    res = await run_search(
        models=models,
        scenarios=scenarios,
        min_quality=0.80,
        budget_usd=Decimal("5.0"),
        evaluate=always_incomplete,
        baseline={"analyze": "m1", "draft": "m1", "verify": "m1"},
        selected_in_path=None,
        selected_out_path=sel_out,
        csv_out_path=tmp_path / "opt.csv",
        screen_n=4,
        rungs=[4],
    )

    assert res.status == "infeasible"
    assert res.chosen_combo == {}
    assert sel_out.read_text(encoding="utf-8") == original_content
