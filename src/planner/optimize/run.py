from __future__ import annotations

from collections import Counter
from datetime import date
from decimal import Decimal
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import typer
import yaml

from planner.api.schemas import PipelineConfig
from planner.api.state import build_app_state
from planner.budget.ledger import Ledger, estimate_input_tokens
from planner.config import ConfigError, Settings, apply_judge_override
from planner.corpus import load_corpus
from planner.evaluation.runner import load_scenarios, run_eval
from planner.llm.types import Message
from planner.optimize.search import (
    DEFAULT_STEP_TOKENS,
    STEPS,
    EvalResult,
    OptimizeResult,
    load_available_models,
    model_fits_step,
    order_representative_scenarios,
    run_search,
    step_cost_usd,
)
from planner.pipeline.stepcache import StepCache
from planner.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)


def measure_step_tokens(
    scenarios_subset: list[dict[str, Any]],
    pipe_cfg: PipelineConfig,
    as_of_date: date,
    prompts_dir: Path = Path("prompts"),
    corpus_path: Path = Path("config/corpus.yaml"),
    retriever: Retriever | None = None,
) -> dict[str, tuple[float, float]]:
    """Build analyze, draft, and verify prompts locally (no LLM calls) and return (p95_est_in, max_tokens)."""
    if not scenarios_subset:
        raise ValueError("Cannot measure step tokens from empty scenarios.")
    prompts = {
        name: (prompts_dir / f"{name}.md").read_text(encoding="utf-8")
        for name in ("analyze", "draft", "verify")
    }
    corpus = load_corpus(corpus_path)
    ret = retriever or Retriever(corpus_path=corpus_path)

    in_counts: dict[str, list[int]] = {"analyze": [], "draft": [], "verify": []}
    for sc in scenarios_subset:
        raw_text = str(sc["scenario"]).replace("<scenario>", "").replace("</scenario>", "")
        p_an = prompts["analyze"].replace("{scenario}", raw_text)
        in_counts["analyze"].append(estimate_input_tokens([Message(role="user", content=p_an)]))

        standin_queries = [
            raw_text,
            "SEBI NSE algorithmic trading API static IP two factor authentication",
            "Research Analyst stock broker algo provider registration compliance",
            "exchange circular operational modalities risk management audit trail",
        ]
        scored = ret.search(standin_queries, as_of_date, final_k=pipe_cfg.context_max_chunks)
        context_str = "\n\n".join(
            f"[C{idx}] {item.chunk.document} | p.{item.chunk.page} | §{item.chunk.section_path} | "
            f"{corpus[item.chunk.doc_id].status} | {corpus[item.chunk.doc_id].date.isoformat()}\n{item.chunk.text}"
            for idx, item in enumerate(scored, start=1)
        )
        standin_activities = (
            "Actor: Stockbroker / Algo Provider / Research Analyst\n"
            "Activities:\n"
            "- Operate trading API or algorithmic execution workflow\n"
            "- Comply with static IP, authentication, and registration requirements\n"
            "- Maintain required risk checks, approvals, and audit trails"
        )
        p_dr = (
            prompts["draft"]
            .replace("{activities}", standin_activities)
            .replace("{context}", context_str)
            .replace("{scenario}", raw_text)
        )
        in_counts["draft"].append(estimate_input_tokens([Message(role="user", content=p_dr)]))

        pairs = [
            f'{idx}. Claim: "Comply with regulatory obligation {idx}" | Quote: "{" ".join(item.chunk.text.split()[:22])}"'
            for idx, item in enumerate(scored[:6], start=1)
        ]
        if not pairs:
            pairs = ['1. Claim: "Comply with framework obligations" | Quote: "Brokers must follow circular rules."']
        p_vf = prompts["verify"].replace("{pairs}", "\n".join(pairs))
        in_counts["verify"].append(estimate_input_tokens([Message(role="user", content=p_vf)]))

    step_max = {
        "analyze": float(pipe_cfg.steps.analyze.max_tokens),
        "draft": float(pipe_cfg.steps.draft.max_tokens),
        "verify": float(pipe_cfg.steps.verify.max_tokens),
    }
    return {
        s: (float(math.ceil(float(np.percentile(in_counts[s], 95)))), step_max[s])
        for s in STEPS
    }


def _print_measured_and_eligibility(
    step_tokens: dict[str, tuple[float, float]],
    models: dict[str, Any],
    limit_safety: float,
    print_dropped: bool = False,
) -> None:
    typer.echo("Measured step token sizes (p95 est_in + max_tokens from pipeline.yaml) and eligible models:")
    for step in STEPS:
        in_t, max_out = step_tokens[step]
        total_tok = math.ceil(in_t + max_out)
        elig_str = [
            f"{mid}(${float(step_cost_usd(cfg, in_t, max_out)):.5f})"
            for mid, cfg in models.items()
            if model_fits_step(cfg, (in_t, max_out), limit_safety)
        ]
        typer.echo(
            f"  {step:8s}: est_in_p95={in_t:.0f}, max_tokens={max_out:.0f}, total={total_tok} | "
            f"eligible={', '.join(elig_str) or 'NONE'}"
        )
    if print_dropped:
        dropped_msgs = []
        for step in STEPS:
            in_t, max_out = step_tokens[step]
            total_tok = math.ceil(in_t + max_out)
            for mid, cfg in models.items():
                if not model_fits_step(cfg, (in_t, max_out), limit_safety):
                    cap = max(1, math.floor(cfg.limits.tokens_per_minute * limit_safety))
                    dropped_msgs.append(f"  dropped ({step}, {mid}): tpm_infeasible ({total_tok} > tpm*safety={cap})")
        if dropped_msgs:
            typer.echo("Dropped (step, model) pairs:")
            for line in dropped_msgs:
                typer.echo(line)


def _print_dry_run_plan(
    result: OptimizeResult,
    models: dict[str, Any],
    scenarios_count: int,
    min_quality: float,
    budget_usd: float,
    limit_safety: float,
    screen_n: int,
    rungs: list[int],
    primary_judge: str | None,
) -> None:
    typer.echo(
        f"=== Optimization Plan (DRY RUN) | split scenarios={scenarios_count} | min_quality={min_quality:.2f} | budget=${budget_usd:.2f} ==="
    )
    _print_measured_and_eligibility(result.step_tokens, models, limit_safety, print_dropped=True)

    missing_steps = [s for s in STEPS if not result.eligible_models.get(s)]
    if missing_steps:
        return

    eligible_lists = result.eligible_models
    eligible_counts = {s: len(eligible_lists[s]) for s in STEPS}
    typer.echo(f"Baseline: {result.chosen_combo}")
    eff_rungs = sorted({r for r in rungs if 0 < r < scenarios_count} | {scenarios_count})
    first_rung = eff_rungs[0]
    eff_screen_n = min(screen_n, scenarios_count)
    screen_unique = 1 + sum(max(0, c - 1) for c in eligible_counts.values())
    screen_evals = screen_unique * eff_screen_n
    calls_per_eval = len(STEPS) + 1
    worst_scens = screen_evals + len(result.candidates) * first_rung
    exp_scens = screen_evals + min(10, len(result.candidates)) * first_rung
    typer.echo(
        f"Brute-force upper bound: {result.brute_force_evals} scenario evaluations ({len(models)}^3 x {scenarios_count})"
    )
    typer.echo(
        f"Call estimate ({calls_per_eval} LLM calls/scenario = {len(STEPS)} steps + 1 judge, screen={screen_unique}x{eff_screen_n}={screen_evals}, first_rung={first_rung}):"
    )
    typer.echo(
        f"  Worst case (screen + all {len(result.candidates)} candidates at rung {first_rung}): "
        f"{worst_scens} scenarios = {worst_scens * calls_per_eval} LLM calls"
    )
    typer.echo(
        f"  Expected   (screen + {min(10, len(result.candidates))} candidates at rung {first_rung}): "
        f"{exp_scens} scenarios = {exp_scens * calls_per_eval} LLM calls"
    )

    screen_model_hits: Counter[str] = Counter()
    seen_screen: set[tuple[str, ...]] = set()
    for s in STEPS:
        for mid in eligible_lists[s]:
            c = {**result.chosen_combo, s: mid}
            key = tuple(c[st] for st in STEPS)
            if key in seen_screen:
                continue
            seen_screen.add(key)
            for st in STEPS:
                screen_model_hits[c[st]] += eff_screen_n

    worst_cand_hits: Counter[str] = Counter()
    for c, _ in result.candidates:
        for st in STEPS:
            worst_cand_hits[c[st]] += first_rung

    exp_cand_hits: Counter[str] = Counter()
    for c, _ in result.candidates[:10]:
        for st in STEPS:
            exp_cand_hits[c[st]] += first_rung

    typer.echo("Model daily limits (requests_per_day) vs estimated calls:")
    for mid, cfg in models.items():
        w_calls = screen_model_hits[mid] + worst_cand_hits[mid] + (worst_scens if mid == primary_judge else 0)
        e_calls = screen_model_hits[mid] + exp_cand_hits[mid] + (exp_scens if mid == primary_judge else 0)
        rpd = cfg.limits.requests_per_day
        rpd_str = str(rpd) if rpd is not None else "unlimited"
        note = " (includes fixed judge)" if mid == primary_judge else ""
        typer.echo(f"  {mid:18s}: rpd={rpd_str:9s} | worst={w_calls:4d} calls | expected={e_calls:3d} calls{note}")
        if rpd is not None and w_calls > rpd:
            typer.echo(f"  WARNING: {mid} worst-case calls ({w_calls}) exceed requests_per_day ({rpd})!")

    typer.echo(f"Candidates ({len(result.candidates)} total, sorted by est_cost_usd ascending):")
    for idx, (combo, est_c) in enumerate(result.candidates, start=1):
        typer.echo(
            f"  {idx:2d}. analyze={combo['analyze']:18s} draft={combo['draft']:18s} verify={combo['verify']:18s} est=${float(est_c):.6f}"
        )


def _mean_step_tokens(scenario_records: list[dict[str, Any]]) -> dict[str, tuple[float, float]] | None:
    acc: dict[str, list[tuple[int, int]]] = {}
    for rec in scenario_records:
        for step, pair in (rec.get("step_tokens") or {}).items():
            acc.setdefault(step, []).append((int(pair[0]), int(pair[1])))
    if not acc:
        return None
    return {
        step: (sum(p[0] for p in pairs) / len(pairs), sum(p[1] for p in pairs) / len(pairs))
        for step, pairs in acc.items()
    }


def _filter_models(models: dict[str, Any], model_ids: list[str] | None) -> dict[str, Any]:
    if not model_ids:
        return models
    missing = [mid for mid in model_ids if mid not in models]
    if missing:
        raise ValueError(f"Requested models not available with API keys: {missing}")
    return {mid: models[mid] for mid in model_ids}


async def run_optimize_cli(
    eval_file: Path = Path("eval/scenarios.jsonl"),
    min_quality: float = 0.8,
    budget_usd: float = 5.0,
    split: str = "dev",
    concurrency: int = 2,
    dry_run: bool = False,
    models_filter: list[str] | None = None,
    screen_n: int = 6,
    rungs: list[int] | None = None,
    max_evals: int | None = None,
    seed: int = 7,
    pipeline_path: Path | None = None,
    selected_path: Path | None = None,
    csv_path: Path = Path("reports/optimize.csv"),
) -> OptimizeResult:
    """Execute constrained search (or dry-run plan output) from config and scenarios files.

    pipeline_path and selected_path default to the PIPELINE_CONFIG and SELECTED_CONFIG settings,
    so optimize writes the same selected.yaml the service reads.
    """
    settings = Settings()
    pipeline_path = pipeline_path or Path(settings.PIPELINE_CONFIG)
    selected_path = selected_path or Path(settings.SELECTED_CONFIG)
    all_models = load_available_models(Path(settings.MODELS_CONFIG))
    models = _filter_models(all_models, models_filter)
    scenarios = load_scenarios(eval_file, split=split)
    raw_pipeline = apply_judge_override(
        yaml.safe_load(pipeline_path.read_text(encoding="utf-8")), settings.JUDGE_CHAIN
    )
    pipe_cfg = PipelineConfig.model_validate(raw_pipeline)
    limit_safety = float(raw_pipeline.get("reliability", {}).get("limit_safety", 0.9))
    eff_rungs = rungs if rungs is not None else [6, 12]
    primary_judge = pipe_cfg.eval.judge_chain[0] if (pipe_cfg.eval and pipe_cfg.eval.judge_chain) else None
    judge_ids = list(pipe_cfg.eval.judge_chain) if pipe_cfg.eval else []
    if not any(mid in all_models for mid in judge_ids):
        raise ConfigError(
            f"pipeline.yaml eval.judge_chain {judge_ids} names no usable model; available models with an API key: "
            f"{sorted(all_models)}. Set judge_chain to one of them before running optimize."
        )
    if not models:
        raise ConfigError(
            f"No candidate models: --models matched none of the available models {sorted(all_models)}."
        )

    ordered_ids = order_representative_scenarios(scenarios, seed=seed)
    by_id = {sc["id"]: sc for sc in scenarios}
    first_screen = [by_id[sid] for sid in ordered_ids[: min(screen_n, len(ordered_ids))]]

    retriever = Retriever()
    try:
        measured_tokens = measure_step_tokens(first_screen, pipe_cfg, settings.AS_OF_DATE, retriever=retriever)
    except Exception as exc:
        logger.warning("Falling back to DEFAULT_STEP_TOKENS; failed to build real prompts: %s", exc)
        measured_tokens = dict(DEFAULT_STEP_TOKENS)

    if dry_run:
        async def _unused_eval(combo: dict[str, str], sids: list[str], budget_cap_usd: Decimal) -> EvalResult:
            _ = (combo, sids, budget_cap_usd)
            raise AssertionError("dry_run must not evaluate")

        res = await run_search(
            models=models,
            scenarios=scenarios,
            min_quality=min_quality,
            budget_usd=budget_usd,
            evaluate=_unused_eval,
            limit_safety=limit_safety,
            selected_in_path=selected_path,
            selected_out_path=None,
            csv_out_path=None,
            as_of_date=settings.AS_OF_DATE,
            dry_run=True,
            seed=seed,
            screen_n=screen_n,
            rungs=eff_rungs,
            max_evals=max_evals,
            step_tokens=measured_tokens,
        )
        _print_dry_run_plan(
            res,
            models,
            len(scenarios),
            min_quality,
            budget_usd,
            limit_safety,
            screen_n,
            eff_rungs,
            primary_judge,
        )
        missing_steps = [s for s in STEPS if not res.eligible_models.get(s)]
        if missing_steps:
            typer.echo(f"INFEASIBLE: no eligible models fit TPM limits for step(s): {', '.join(missing_steps)}.", err=True)
            raise typer.Exit(code=2)
        return res

    _print_measured_and_eligibility(measured_tokens, models, limit_safety, print_dropped=True)
    missing_steps = [s for s in STEPS if not any(model_fits_step(cfg, measured_tokens[s], limit_safety) for cfg in models.values())]
    if missing_steps:
        typer.echo(f"INFEASIBLE: no eligible models fit TPM limits for step(s): {', '.join(missing_steps)}.", err=True)
        raise typer.Exit(code=2)

    state = build_app_state(
        settings=settings,
        pipeline_path=pipeline_path,
        selected_path=selected_path,
        warm_retriever=False,
    )
    state.retriever = retriever
    step_cache = StepCache()
    judge_est = Decimal("0")
    if pipe_cfg.eval:
        for jm in pipe_cfg.eval.judge_chain:
            if jm in models:
                judge_est = step_cost_usd(models[jm], 1500.0, 500.0)
                break

    async def _evaluate(combo: dict[str, str], scenario_ids: list[str], budget_cap_usd: Decimal) -> EvalResult:
        # Honest measurement: each step uses its single chosen model and shares one hard budget ledger.
        chains = {s: [m] for s, m in combo.items()}
        subset = [by_id[sid] for sid in scenario_ids]
        shared_ledger = Ledger(budget_cap_usd)
        payload = await run_eval(
            scenarios_path=eval_file,
            selected_chains=chains,
            split=split,
            concurrency=concurrency,
            state=state,
            pipeline_path=pipeline_path,
            close_pool=False,
            scenarios_override=subset,
            step_cache=step_cache,
            write_reports=False,
            use_answer_cache=False,
            shared_ledger=shared_ledger,
        )
        summary = payload["summary"]
        total_spent = float(shared_ledger.spent)
        ans_spent = sum(
            float(r["answer"]["usage"]["cost_usd"])
            for r in payload["scenarios"]
            if r.get("answer") is not None
        )
        judge_spent = max(0.0, total_spent - ans_spent)
        return EvalResult(
            quality=float(summary["quality_mean"]),
            ci_low=float(summary["quality_ci_low"]),
            ci_high=float(summary["quality_ci_high"]),
            halluc=float(summary["hallucination_rate_micro"]),
            cost_per_answer=ans_spent / len(subset) if subset else 0.0,
            p50=float(summary["latency_p50_ms"]),
            p95=float(summary["latency_p95_ms"]),
            n=len(subset),
            complete=(
                int(summary.get("judge_failed", 0)) == 0
                and int(summary.get("plan_failed", 0)) == 0
                and int(summary["n_scenarios"]) == len(subset)
            ),
            step_tokens=_mean_step_tokens(payload["scenarios"]),
            judge_cost=judge_spent,
        )

    try:
        res = await run_search(
            models=models,
            scenarios=scenarios,
            min_quality=min_quality,
            budget_usd=budget_usd,
            evaluate=_evaluate,
            limit_safety=limit_safety,
            judge_est_per_scenario=judge_est,
            selected_in_path=selected_path,
            selected_out_path=selected_path,
            csv_out_path=csv_path,
            as_of_date=settings.AS_OF_DATE,
            dry_run=False,
            seed=seed,
            screen_n=screen_n,
            rungs=eff_rungs,
            max_evals=max_evals,
            step_tokens=measured_tokens,
            fallback_models=all_models,
        )
    finally:
        await state.pool.aclose()

    typer.echo(
        f"Summary: evaluated={res.scenarios_evaluated} vs brute_force={res.brute_force_evals} "
        f"| total_spent=${float(res.total_spent_usd):.6f} | status={res.status} | chosen={res.chosen_combo}"
    )
    if res.status == "infeasible":
        if res.best_quality <= 0.0 or not res.chosen_combo:
            typer.echo(
                f"INFEASIBLE: no complete positive-quality result obtained; {selected_path} left unchanged.",
                err=True,
            )
        else:
            typer.echo(
                f"INFEASIBLE: highest complete quality {res.best_quality:.4f} (n={res.best_n}) is below min_quality {min_quality:.2f}.",
                err=True,
            )
        raise typer.Exit(code=2)
    return res
