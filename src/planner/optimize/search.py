from __future__ import annotations

from collections.abc import Awaitable, Callable
import csv
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
import inspect
import itertools
import logging
import os
from pathlib import Path
import random
from typing import Any

import yaml

from planner.budget.ledger import BudgetExceededError, Ledger, RequestBudget
from planner.config import ModelConfig, load_models

logger = logging.getLogger(__name__)

STEPS: tuple[str, ...] = ("analyze", "draft", "verify")

DEFAULT_STEP_TOKENS: dict[str, tuple[float, float]] = {
    "analyze": (400.0, 180.0),
    "draft": (4800.0, 1000.0),
    "verify": (900.0, 220.0),
}

CSV_COLUMNS: list[str] = [
    "phase",
    "analyze",
    "draft",
    "verify",
    "n_scenarios",
    "quality",
    "ci_low",
    "ci_high",
    "hallucination_rate",
    "cost_per_answer_usd",
    "p50_ms",
    "p95_ms",
    "est_cost_usd",
    "status",
    "spent_so_far_usd",
]


@dataclass
class EvalResult:
    """Result returned by an evaluation callable for a combo over n scenarios."""

    quality: float
    ci_low: float
    ci_high: float
    halluc: float
    cost_per_answer: float
    p50: float
    p95: float
    n: int
    complete: bool
    step_tokens: dict[str, tuple[float, float]] | None = None
    judge_cost: float = 0.0


@dataclass
class OptimizeResult:
    """Summary and artifacts produced by constrained optimization search."""

    status: str  # "pass" | "infeasible" | "dry_run"
    chosen_combo: dict[str, str]
    selected_chains: dict[str, list[str]]
    best_quality: float
    brute_force_evals: int
    scenarios_evaluated: int
    total_spent_usd: Decimal
    step_tokens: dict[str, tuple[float, float]]
    candidates: list[tuple[dict[str, str], Decimal]] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)


def load_available_models(
    models_path: Path = Path("config/models.yaml"),
) -> dict[str, ModelConfig]:
    """Load models from models.yaml, keeping only those whose API key env var is set."""
    models_file = load_models(models_path)
    return {
        m.id: m
        for m in models_file.models
        if os.environ.get(m.api_key_env)
    }


def order_representative_scenarios(
    scenarios: list[dict[str, Any]] | list[str],
    seed: int = 7,
) -> list[str]:
    """Shuffle scenario IDs deterministically with seed, putting one not_allowed, unsettled, and amended first."""
    if not scenarios:
        return []
    items = [dict(s) if isinstance(s, dict) else {"id": str(s), "tags": []} for s in scenarios]
    rng = random.Random(seed)
    rng.shuffle(items)

    picked: list[str] = []
    seen: set[str] = set()
    for required_tag in ("not_allowed", "unsettled", "amended"):
        for item in items:
            sid = str(item["id"])
            if sid not in seen and required_tag in (item.get("tags") or []):
                picked.append(sid)
                seen.add(sid)
                break
    for item in items:
        sid = str(item["id"])
        if sid not in seen:
            picked.append(sid)
            seen.add(sid)
    return picked


def step_cost_usd(cfg: ModelConfig, in_tok: float, out_tok: float) -> Decimal:
    """Estimate USD cost of a single step execution given mean input/output tokens."""
    return (
        Decimal(str(in_tok)) * cfg.price_per_million_tokens.input
        + Decimal(str(out_tok)) * cfg.price_per_million_tokens.output
    ) / Decimal("1000000")


def est_combo_cost(
    combo: dict[str, str],
    models: dict[str, ModelConfig],
    step_tokens: dict[str, tuple[float, float]],
) -> Decimal:
    """Compute estimated per-answer USD cost for a (analyze, draft, verify) combination."""
    return sum(
        (step_cost_usd(models[m], *step_tokens[s]) for s, m in combo.items()),
        Decimal("0"),
    )


def model_fits_step(
    cfg: ModelConfig,
    tokens_pair: tuple[float, float],
    safety: float = 0.9,
) -> bool:
    """Return True if a step's estimated tokens fit within the model's tpm * safety cap."""
    return (tokens_pair[0] + tokens_pair[1]) <= (cfg.limits.tokens_per_minute * safety)


def _combo_key(combo: dict[str, str], steps: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(combo[s] for s in steps)


def _default_baseline(
    models: dict[str, ModelConfig],
    steps: tuple[str, ...],
    step_tokens: dict[str, tuple[float, float]],
    selected_path: Path | None = Path("config/selected.yaml"),
) -> dict[str, str]:
    raw_sel: dict[str, list[str]] = {}
    if selected_path is not None and selected_path.exists():
        raw_sel = yaml.safe_load(selected_path.read_text(encoding="utf-8")) or {}
    out: dict[str, str] = {}
    for s in steps:
        primaries = [m for m in raw_sel.get(s, []) if m in models]
        if primaries:
            out[s] = primaries[0]
        else:
            out[s] = min(models, key=lambda mid: step_cost_usd(models[mid], *step_tokens[s]))
    return out


def _make_row(
    phase: str,
    combo: dict[str, str],
    n_scenarios: int,
    est_cost: Decimal,
    status: str,
    spent: Decimal,
    res: EvalResult | None = None,
) -> dict[str, Any]:
    return {
        "phase": phase,
        "analyze": combo.get("analyze", ""),
        "draft": combo.get("draft", ""),
        "verify": combo.get("verify", ""),
        "n_scenarios": n_scenarios,
        "quality": round(res.quality, 4) if res is not None else "",
        "ci_low": round(res.ci_low, 4) if res is not None else "",
        "ci_high": round(res.ci_high, 4) if res is not None else "",
        "hallucination_rate": round(res.halluc, 4) if res is not None else "",
        "cost_per_answer_usd": round(res.cost_per_answer, 6) if res is not None else "",
        "p50_ms": round(res.p50, 1) if res is not None else "",
        "p95_ms": round(res.p95, 1) if res is not None else "",
        "est_cost_usd": round(float(est_cost), 6),
        "status": status,
        "spent_so_far_usd": round(float(spent), 6),
    }


def _write_selected_yaml(
    path: Path,
    selected_chains: dict[str, list[str]],
    min_quality: float,
    status: str,
    quality: float,
    run_date: date,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# min_quality: {min_quality:.2f}\n"
        f"# status: {status}\n"
        f"# quality: {quality:.4f}\n"
        f"# date: {run_date.isoformat()}\n"
    )
    body = yaml.safe_dump(selected_chains, sort_keys=False)
    path.write_text(header + body, encoding="utf-8")


def _write_optimize_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


async def _call_eval(
    evaluate: Callable[[dict[str, str], list[str], Decimal], EvalResult | Awaitable[EvalResult]],
    combo: dict[str, str],
    scenario_ids: list[str],
    budget_cap_usd: Decimal,
) -> EvalResult:
    result = evaluate(dict(combo), list(scenario_ids), budget_cap_usd)
    if inspect.isawaitable(result):
        return await result
    return result


async def run_search(
    models: dict[str, ModelConfig],
    scenarios: list[dict[str, Any]] | list[str],
    min_quality: float,
    budget_usd: Decimal | float,
    evaluate: Callable[[dict[str, str], list[str], Decimal], EvalResult | Awaitable[EvalResult]],
    steps: tuple[str, ...] = STEPS,
    baseline: dict[str, str] | None = None,
    limit_safety: float = 0.9,
    judge_est_per_scenario: Decimal = Decimal("0"),
    selected_out_path: Path | None = Path("config/selected.yaml"),
    csv_out_path: Path | None = Path("reports/optimize.csv"),
    selected_in_path: Path | None = Path("config/selected.yaml"),
    as_of_date: date | None = None,
    dry_run: bool = False,
    seed: int = 7,
    screen_n: int = 6,
    rungs: list[int] | tuple[int, ...] = (6, 12),
    max_evals: int | None = None,
) -> OptimizeResult:
    """Run constrained branch-and-bound + successive-halving model search within budget_usd."""
    if not models:
        raise ValueError("No models with available API keys.")
    scenario_ids = order_representative_scenarios(scenarios, seed=seed)
    if not scenario_ids:
        raise ValueError("Scenarios list cannot be empty.")

    step_tokens = dict(DEFAULT_STEP_TOKENS)
    base_combo = baseline or _default_baseline(models, steps, step_tokens, selected_in_path)
    brute_force_evals = (len(models) ** len(steps)) * len(scenario_ids)

    if dry_run:
        eligible = {
            s: [mid for mid, cfg in models.items() if model_fits_step(cfg, step_tokens[s], limit_safety)]
            for s in steps
        }
        cand_list = [
            (dict(zip(steps, tup)), est_combo_cost(dict(zip(steps, tup)), models, step_tokens))
            for tup in itertools.product(*(eligible[s] for s in steps))
        ]
        cand_list.sort(key=lambda item: (item[1], tuple(item[0][s] for s in steps)))
        return OptimizeResult(
            status="dry_run",
            chosen_combo=base_combo,
            selected_chains={s: [base_combo[s]] for s in steps},
            best_quality=0.0,
            brute_force_evals=brute_force_evals,
            scenarios_evaluated=0,
            total_spent_usd=Decimal("0"),
            step_tokens=step_tokens,
            candidates=cand_list,
            rows=[],
        )

    budget_cap = Decimal(str(budget_usd))
    ledger = Ledger(budget_cap)
    opt_budget = RequestBudget(budget_cap, ledger)
    rows: list[dict[str, Any]] = []
    eval_memo: dict[tuple[tuple[str, ...], int], EvalResult] = {}
    scenarios_evaluated = 0
    hit_eval_limit = False

    async def _reserve_and_eval(
        phase: str,
        combo: dict[str, str],
        sids: list[str],
    ) -> tuple[EvalResult | None, Decimal, str]:
        nonlocal scenarios_evaluated, hit_eval_limit
        est_c = est_combo_cost(combo, models, step_tokens)
        n = len(sids)
        if hit_eval_limit or (max_evals is not None and scenarios_evaluated >= max_evals):
            hit_eval_limit = True
            rows.append(_make_row(phase, combo, n, est_c, "skipped_limit", ledger.spent))
            return None, est_c, "skipped_limit"

        projected = (Decimal(n) * est_c * Decimal("1.3")) + (Decimal(n) * judge_est_per_scenario)
        try:
            res = await opt_budget.reserve(projected)
        except BudgetExceededError:
            rows.append(_make_row(phase, combo, n, est_c, "skipped_budget", ledger.spent))
            return None, est_c, "skipped_budget"

        out = await _call_eval(evaluate, combo, sids, projected)
        scenarios_evaluated += out.n
        actual = (Decimal(str(out.cost_per_answer)) * Decimal(out.n)) + Decimal(str(out.judge_cost))
        effective_complete = out.complete
        if actual > projected:
            logger.error("Evaluation spend %s exceeded projected cap %s for %s", actual, projected, combo)
            effective_complete = False
        await opt_budget.commit(res, min(actual, projected), 0, 0)
        checked = EvalResult(
            quality=out.quality,
            ci_low=out.ci_low,
            ci_high=out.ci_high,
            halluc=out.halluc,
            cost_per_answer=out.cost_per_answer,
            p50=out.p50,
            p95=out.p95,
            n=out.n,
            complete=effective_complete,
            step_tokens=out.step_tokens,
            judge_cost=out.judge_cost,
        )
        eval_memo[(_combo_key(combo, steps), len(sids))] = checked
        return checked, est_c, "ok"

    # Phase a: CALIBRATE on up to 4 scenarios with baseline
    cal_ids = scenario_ids[: min(4, len(scenario_ids))]
    cal_res, cal_est, _ = await _reserve_and_eval("calibrate", base_combo, cal_ids)
    if cal_res is not None:
        if cal_res.step_tokens:
            for s in steps:
                if s in cal_res.step_tokens:
                    step_tokens[s] = cal_res.step_tokens[s]
        rows.append(
            _make_row(
                "calibrate",
                base_combo,
                cal_res.n,
                est_combo_cost(base_combo, models, step_tokens),
                "calibrated" if cal_res.complete else "incomplete",
                ledger.spent,
                cal_res,
            )
        )

    # Phase b: SCREEN per step, fixing other steps at baseline
    screen_ids = scenario_ids[: min(screen_n, len(scenario_ids))]
    survivors: dict[str, list[str]] = {s: [] for s in steps}
    for s in steps:
        sorted_mids = sorted(models.keys(), key=lambda mid: step_cost_usd(models[mid], *step_tokens[s]))
        for mid in sorted_mids:
            if not model_fits_step(models[mid], step_tokens[s], limit_safety):
                combo = {**base_combo, s: mid}
                rows.append(_make_row("screen", combo, 0, est_combo_cost(combo, models, step_tokens), "skipped_tpm", ledger.spent))
                continue
            combo = {**base_combo, s: mid}
            mkey = (_combo_key(combo, steps), len(screen_ids))
            est_c = est_combo_cost(combo, models, step_tokens)
            if mkey in eval_memo:
                res = eval_memo[mkey]
            else:
                res, est_c, skip_reason = await _reserve_and_eval("screen", combo, screen_ids)
                if res is None:
                    continue
                if not res.complete:
                    rows.append(_make_row("screen", combo, res.n, est_c, "incomplete", ledger.spent, res))
                    continue
                status = "survived" if res.quality >= min_quality - 0.10 else "screened_out"
                rows.append(_make_row("screen", combo, res.n, est_c, status, ledger.spent, res))
            if res.complete and res.quality >= min_quality - 0.10 and mid not in survivors[s]:
                survivors[s].append(mid)

    # Phase c: ENUMERATE surviving combinations sorted by est_cost ascending
    candidates: list[tuple[dict[str, str], Decimal]] = [
        (dict(zip(steps, tup)), est_combo_cost(dict(zip(steps, tup)), models, step_tokens))
        for tup in itertools.product(*(survivors[s] for s in steps))
    ]
    candidates.sort(key=lambda item: (item[1], _combo_key(item[0], steps)))

    # Phase d: SUCCESSIVE HALVING
    eff_rungs = sorted({r for r in rungs if 0 < r < len(scenario_ids)} | {len(scenario_ids)})
    winner: tuple[dict[str, str], EvalResult, Decimal] | None = None
    best_full: tuple[dict[str, str], EvalResult, Decimal] | None = None
    best_any: tuple[dict[str, str], EvalResult, Decimal] | None = None

    for idx, (combo, c_est) in enumerate(candidates):
        if hit_eval_limit:
            for rem_combo, rem_est in candidates[idx:]:
                rows.append(_make_row("halving", rem_combo, 0, rem_est, "skipped_limit", ledger.spent))
            break
        if winner is not None and c_est >= winner[2]:
            for rem_combo, rem_est in candidates[idx:]:
                rows.append(_make_row("halving", rem_combo, 0, rem_est, "pruned_by_cost", ledger.spent))
            break

        for rung_n in eff_rungs:
            sids = scenario_ids[:rung_n]
            mkey = (_combo_key(combo, steps), rung_n)
            if mkey in eval_memo:
                res = eval_memo[mkey]
                from_memo = True
            else:
                res, c_est, skip_reason = await _reserve_and_eval("halving", combo, sids)
                from_memo = False
                if res is None:
                    break

            if res.complete and (best_any is None or res.quality > best_any[1].quality):
                best_any = (combo, res, c_est)

            if not res.complete:
                if not from_memo:
                    rows.append(_make_row("halving", combo, res.n, c_est, "incomplete", ledger.spent, res))
                break

            is_full = rung_n == len(scenario_ids)
            if is_full:
                if best_full is None or res.quality > best_full[1].quality:
                    best_full = (combo, res, c_est)
                if res.quality >= min_quality:
                    rows.append(_make_row("halving", combo, res.n, c_est, "pass", ledger.spent, res))
                    winner = (combo, res, c_est)
                else:
                    rows.append(_make_row("halving", combo, res.n, c_est, "below_bar", ledger.spent, res))
                break

            if res.quality < min_quality - 0.05:
                if not from_memo:
                    rows.append(_make_row("halving", combo, res.n, c_est, "halved", ledger.spent, res))
                break
            elif not from_memo:
                rows.append(_make_row("halving", combo, res.n, c_est, "continue", ledger.spent, res))

    if winner is not None:
        chosen_combo, chosen_res, _ = winner
        final_status = "pass"
        final_quality = chosen_res.quality
    else:
        final_status = "infeasible"
        if best_full is not None:
            chosen_combo, chosen_res, _ = best_full
            final_quality = chosen_res.quality
        elif best_any is not None:
            chosen_combo, chosen_res, _ = best_any
            final_quality = chosen_res.quality
        else:
            chosen_combo = dict(base_combo)
            final_quality = cal_res.quality if (cal_res is not None and cal_res.complete) else 0.0

    selected_chains: dict[str, list[str]] = {}
    for s in steps:
        fallbacks = [
            m
            for m in sorted(
                (mid for mid in (survivors[s] or list(models.keys())) if mid != chosen_combo[s]),
                key=lambda mid: step_cost_usd(models[mid], *step_tokens[s]),
            )
        ]
        selected_chains[s] = [chosen_combo[s], *fallbacks]

    run_date = as_of_date or date.today()
    if selected_out_path is not None:
        _write_selected_yaml(selected_out_path, selected_chains, min_quality, final_status, final_quality, run_date)
    if csv_out_path is not None:
        _write_optimize_csv(csv_out_path, rows)

    return OptimizeResult(
        status=final_status,
        chosen_combo=chosen_combo,
        selected_chains=selected_chains,
        best_quality=final_quality,
        brute_force_evals=brute_force_evals,
        scenarios_evaluated=scenarios_evaluated,
        total_spent_usd=ledger.spent,
        step_tokens=step_tokens,
        candidates=candidates,
        rows=rows,
    )
