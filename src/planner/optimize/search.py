from __future__ import annotations

from collections.abc import Awaitable, Callable
import csv
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
import inspect
import itertools
import logging
import math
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
    "analyze": (400.0, 1000.0),
    "draft": (4800.0, 1800.0),
    "verify": (900.0, 1200.0),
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
    eligible_models: dict[str, list[str]] = field(default_factory=dict)
    dropped_tpm: list[tuple[str, str]] = field(default_factory=list)
    best_n: int = 0
    best_ci: tuple[float, float] = (0.0, 0.0)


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
    """Estimate USD cost of a single step execution given input/output tokens."""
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
    """Match SlidingWindowLimiter.acquire() RequestTooLargeError check: est_tokens <= max(1, floor(tpm * safety))."""
    tpm_cap = max(1, math.floor(cfg.limits.tokens_per_minute * safety))
    est_tokens = math.ceil(tokens_pair[0] + tokens_pair[1] + cfg.extra_output_tokens)
    return est_tokens <= tpm_cap


def _combo_key(combo: dict[str, str], steps: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(combo[s] for s in steps)


def _default_baseline(
    eligible: dict[str, list[str]],
    models: dict[str, ModelConfig],
    steps: tuple[str, ...],
    cost_tokens: dict[str, tuple[float, float]],
    selected_path: Path | None = Path("config/selected.yaml"),
) -> dict[str, str]:
    raw_sel: dict[str, list[str]] = {}
    if selected_path is not None and selected_path.exists():
        raw_sel = yaml.safe_load(selected_path.read_text(encoding="utf-8")) or {}
    out: dict[str, str] = {}
    for s in steps:
        elig_set = set(eligible[s])
        primaries = [m for m in raw_sel.get(s, []) if m in elig_set]
        if primaries:
            out[s] = primaries[0]
        else:
            out[s] = min(eligible[s], key=lambda mid: step_cost_usd(models[mid], *cost_tokens[s]))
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
    n_scenarios: int,
    ci: tuple[float, float],
    run_date: date,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# min_quality: {min_quality:.2f}\n"
        f"# status: {status}\n"
        f"# quality: {quality:.4f}\n"
        f"# n: {n_scenarios}\n"
        f"# ci_95: [{ci[0]:.4f}, {ci[1]:.4f}]\n"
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
    step_tokens: dict[str, tuple[float, float]] | None = None,
    fallback_models: dict[str, ModelConfig] | None = None,
) -> OptimizeResult:
    """Run constrained branch-and-bound + successive-halving model search within budget_usd."""
    if not models:
        raise ValueError("No models with available API keys.")
    scenario_ids = order_representative_scenarios(scenarios, seed=seed)
    if not scenario_ids:
        raise ValueError("Scenarios list cannot be empty.")

    fit_tokens: dict[str, tuple[float, float]] = dict(step_tokens) if step_tokens is not None else dict(DEFAULT_STEP_TOKENS)
    cost_tokens: dict[str, tuple[float, float]] = dict(fit_tokens)

    eligible: dict[str, list[str]] = {
        s: [mid for mid, cfg in models.items() if model_fits_step(cfg, fit_tokens[s], limit_safety)]
        for s in steps
    }
    dropped_tpm: list[tuple[str, str]] = [
        (s, mid) for s in steps for mid in models if mid not in eligible[s]
    ]
    brute_force_evals = (len(models) ** len(steps)) * len(scenario_ids)

    missing_steps = [s for s in steps if not eligible[s]]
    if missing_steps:
        logger.error("No eligible models fit TPM limits for step(s): %s", missing_steps)
        return OptimizeResult(
            status="infeasible",
            chosen_combo={},
            selected_chains={},
            best_quality=0.0,
            brute_force_evals=brute_force_evals,
            scenarios_evaluated=0,
            total_spent_usd=Decimal("0"),
            step_tokens=fit_tokens,
            candidates=[],
            rows=[],
            eligible_models=eligible,
            dropped_tpm=dropped_tpm,
        )

    if baseline is not None and all(baseline.get(s) in eligible[s] for s in steps):
        base_combo = {s: baseline[s] for s in steps}
    else:
        if baseline is not None:
            logger.warning("Provided baseline includes TPM-ineligible model; selecting eligible baseline instead.")
        base_combo = _default_baseline(eligible, models, steps, cost_tokens, selected_in_path)

    if dry_run:
        cand_list = [
            (dict(zip(steps, tup)), est_combo_cost(dict(zip(steps, tup)), models, cost_tokens))
            for tup in itertools.product(*(eligible[s] for s in steps))
        ]
        cand_list.sort(key=lambda item: (item[1], _combo_key(item[0], steps)))
        return OptimizeResult(
            status="dry_run",
            chosen_combo=base_combo,
            selected_chains={s: [base_combo[s]] for s in steps},
            best_quality=0.0,
            brute_force_evals=brute_force_evals,
            scenarios_evaluated=0,
            total_spent_usd=Decimal("0"),
            step_tokens=fit_tokens,
            candidates=cand_list,
            rows=[],
            eligible_models=eligible,
            dropped_tpm=dropped_tpm,
        )

    budget_cap = Decimal(str(budget_usd))
    ledger = Ledger(budget_cap)
    opt_budget = RequestBudget(budget_cap, ledger)
    rows: list[dict[str, Any]] = []
    eval_memo: dict[tuple[tuple[str, ...], int], EvalResult] = {}
    scenarios_evaluated = 0
    hit_eval_limit = False

    def _is_eligible_combo(combo: dict[str, str]) -> bool:
        return all(combo[s] in eligible[s] for s in steps)

    best_complete: tuple[dict[str, str], EvalResult, Decimal] | None = None

    def _consider_complete(combo: dict[str, str], res: EvalResult, c_est: Decimal) -> None:
        nonlocal best_complete
        if not res.complete or res.quality <= 0.0 or not _is_eligible_combo(combo):
            return
        if best_complete is None or (res.n, res.quality) > (best_complete[1].n, best_complete[1].quality):
            best_complete = (dict(combo), res, c_est)

    async def _reserve_and_eval(
        phase: str,
        combo: dict[str, str],
        sids: list[str],
    ) -> tuple[EvalResult | None, Decimal, str]:
        nonlocal scenarios_evaluated, hit_eval_limit
        est_c = est_combo_cost(combo, models, cost_tokens)
        n = len(sids)
        if hit_eval_limit or (max_evals is not None and scenarios_evaluated >= max_evals):
            hit_eval_limit = True
            rows.append(_make_row(phase, combo, n, est_c, "skipped_limit", ledger.spent))
            return None, est_c, "skipped_limit"

        # The evaluator reserves worst-case cost per in-flight request (input + max_tokens),
        # so the cap needs headroom for those reservations; unused headroom is released on commit.
        worst_c = est_combo_cost(combo, models, fit_tokens)
        headroom = Decimal(4) * (worst_c + judge_est_per_scenario)
        projected = (Decimal(n) * est_c * Decimal("1.3")) + (Decimal(n) * judge_est_per_scenario) + headroom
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
        _consider_complete(combo, checked, est_c)
        return checked, est_c, "ok"

    # Phase a: CALIBRATE on up to 4 scenarios with baseline (updates cost_tokens only, never weakens fit_tokens).
    cal_ids = scenario_ids[: min(4, len(scenario_ids))]
    cal_res, _, _ = await _reserve_and_eval("calibrate", base_combo, cal_ids)
    if cal_res is not None:
        if cal_res.step_tokens:
            for s in steps:
                if s in cal_res.step_tokens:
                    cost_tokens[s] = cal_res.step_tokens[s]
        rows.append(
            _make_row(
                "calibrate",
                base_combo,
                cal_res.n,
                est_combo_cost(base_combo, models, cost_tokens),
                "calibrated" if cal_res.complete else "incomplete",
                ledger.spent,
                cal_res,
            )
        )

    # Record dropped ineligible models cleanly in CSV before screening.
    for s, mid in dropped_tpm:
        drop_combo = {**base_combo, s: mid}
        rows.append(_make_row("screen", drop_combo, 0, est_combo_cost(drop_combo, models, cost_tokens), "skipped_tpm", ledger.spent))

    # Phase b: SCREEN eligible models per step against complete baseline (or best complete screen result).
    screen_ids = scenario_ids[: min(screen_n, len(scenario_ids))]
    screen_scores: dict[tuple[str, str], float] = {}
    survivors: dict[str, list[str]] = {s: [] for s in steps}

    async def _get_screen_eval(combo: dict[str, str]) -> tuple[EvalResult | None, Decimal, bool]:
        mkey = (_combo_key(combo, steps), len(screen_ids))
        est_c = est_combo_cost(combo, models, cost_tokens)
        if mkey in eval_memo:
            return eval_memo[mkey], est_c, True
        res, est_c, _ = await _reserve_and_eval("screen", combo, screen_ids)
        return res, est_c, False

    async def _screen_around(center_combo: dict[str, str], threshold_ref: float | None) -> tuple[dict[str, str], EvalResult] | None:
        best_round: tuple[dict[str, str], EvalResult] | None = None
        for s in steps:
            sorted_mids = sorted(eligible[s], key=lambda mid: step_cost_usd(models[mid], *cost_tokens[s]))
            for mid in sorted_mids:
                combo = {**center_combo, s: mid}
                res, est_c, from_memo = await _get_screen_eval(combo)
                if res is None:
                    continue
                if res.complete and res.quality > 0.0:
                    prev_q = screen_scores.get((s, mid), -1.0)
                    if res.quality > prev_q:
                        screen_scores[(s, mid)] = res.quality
                    if best_round is None or res.quality > best_round[1].quality:
                        best_round = (dict(combo), res)

                if not res.complete:
                    if not from_memo:
                        rows.append(_make_row("screen", combo, res.n, est_c, "incomplete", ledger.spent, res))
                    continue

                if threshold_ref is not None:
                    survived = (combo == center_combo) or (res.quality >= threshold_ref - 0.10)
                    if survived and mid not in survivors[s]:
                        survivors[s].append(mid)
                    if not from_memo:
                        rows.append(_make_row("screen", combo, res.n, est_c, "survived" if survived else "screened_out", ledger.spent, res))
                elif not from_memo:
                    rows.append(_make_row("screen", combo, res.n, est_c, "screen_probe", ledger.spent, res))
        return best_round

    base_screen_res, base_screen_est, base_from_memo = await _get_screen_eval(base_combo)
    if base_screen_res is not None and base_screen_res.complete:
        if not base_from_memo:
            rows.append(_make_row("screen", base_combo, base_screen_res.n, base_screen_est, "survived", ledger.spent, base_screen_res))
        for s in steps:
            screen_scores[(s, base_combo[s])] = max(screen_scores.get((s, base_combo[s]), -1.0), base_screen_res.quality)
            survivors[s].append(base_combo[s])
        await _screen_around(base_combo, base_screen_res.quality)
    else:
        if base_screen_res is not None and not base_from_memo:
            rows.append(_make_row("screen", base_combo, base_screen_res.n, base_screen_est, "incomplete", ledger.spent, base_screen_res))
        probe_best = await _screen_around(base_combo, None)
        if probe_best is not None:
            new_center, new_ref_res = probe_best
            survivors = {s: [new_center[s]] for s in steps}
            await _screen_around(new_center, new_ref_res.quality)

    # Phase c: ENUMERATE surviving combinations sorted by est_cost ascending
    candidates: list[tuple[dict[str, str], Decimal]] = [
        (dict(zip(steps, tup)), est_combo_cost(dict(zip(steps, tup)), models, cost_tokens))
        for tup in itertools.product(*(survivors[s] for s in steps))
    ]
    if not candidates and best_complete is not None:
        candidates = [(best_complete[0], est_combo_cost(best_complete[0], models, cost_tokens))]
    candidates.sort(key=lambda item: (item[1], _combo_key(item[0], steps)))

    # Phase d: SUCCESSIVE HALVING
    eff_rungs = sorted({r for r in rungs if 0 < r < len(scenario_ids)} | {len(scenario_ids)})
    winner: tuple[dict[str, str], EvalResult, Decimal] | None = None
    best_full_eval: tuple[dict[str, str], EvalResult, Decimal] | None = None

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
                res, c_est, _ = await _reserve_and_eval("halving", combo, sids)
                from_memo = False
                if res is None:
                    break

            if not res.complete:
                if not from_memo:
                    rows.append(_make_row("halving", combo, res.n, c_est, "incomplete", ledger.spent, res))
                break

            is_full = rung_n == len(scenario_ids)
            if is_full:
                if best_full_eval is None or res.quality > best_full_eval[1].quality:
                    best_full_eval = (combo, res, c_est)
                if res.quality >= min_quality:
                    rows.append(_make_row("halving", combo, res.n, c_est, "pass", ledger.spent, res))
                    winner = (combo, res, c_est)
                else:
                    rows.append(_make_row("halving", combo, res.n, c_est, "below_bar", ledger.spent, res))
                break

            full_floor = best_full_eval[1].quality if best_full_eval is not None else -1.0
            # Advance through rungs if near min_quality bar OR at least as good as best completed full eval.
            if res.quality < min_quality - 0.05 and res.quality < full_floor:
                if not from_memo:
                    rows.append(_make_row("halving", combo, res.n, c_est, "halved", ledger.spent, res))
                break
            elif not from_memo:
                rows.append(_make_row("halving", combo, res.n, c_est, "continue", ledger.spent, res))

    run_date = as_of_date or date.today()
    if winner is not None:
        chosen_combo, chosen_res, _ = winner
        final_status = "pass"
        final_quality = chosen_res.quality
        best_n = chosen_res.n
        best_ci = (chosen_res.ci_low, chosen_res.ci_high)
    elif best_complete is not None:
        chosen_combo, chosen_res, _ = best_complete
        final_status = "infeasible"
        final_quality = chosen_res.quality
        best_n = chosen_res.n
        best_ci = (chosen_res.ci_low, chosen_res.ci_high)
    else:
        # No complete positive-quality fitting result exists: leave selected.yaml UNCHANGED.
        if csv_out_path is not None:
            _write_optimize_csv(csv_out_path, rows)
        return OptimizeResult(
            status="infeasible",
            chosen_combo={},
            selected_chains={},
            best_quality=0.0,
            brute_force_evals=brute_force_evals,
            scenarios_evaluated=scenarios_evaluated,
            total_spent_usd=ledger.spent,
            step_tokens=fit_tokens,
            candidates=candidates,
            rows=rows,
            eligible_models=eligible,
            dropped_tpm=dropped_tpm,
            best_n=0,
            best_ci=(0.0, 0.0),
        )

    selected_chains: dict[str, list[str]] = {}
    for s in steps:
        others = [mid for mid in eligible[s] if mid != chosen_combo[s]]
        others.sort(
            key=lambda mid: (
                -screen_scores.get((s, mid), -1.0),
                step_cost_usd(models[mid], *cost_tokens[s]),
                mid,
            )
        )
        # Tail fallbacks: available models outside the searched set that still fit the step.
        tail = sorted(
            (
                mid
                for mid, cfg in (fallback_models or {}).items()
                if mid not in models and model_fits_step(cfg, fit_tokens[s], limit_safety)
            ),
            key=lambda mid: (step_cost_usd(fallback_models[mid], *cost_tokens[s]), mid),
        )
        selected_chains[s] = [chosen_combo[s], *others, *tail]

    if selected_out_path is not None:
        _write_selected_yaml(
            selected_out_path,
            selected_chains,
            min_quality,
            final_status,
            final_quality,
            best_n,
            best_ci,
            run_date,
        )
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
        step_tokens=fit_tokens,
        candidates=candidates,
        rows=rows,
        eligible_models=eligible,
        dropped_tpm=dropped_tpm,
        best_n=best_n,
        best_ci=best_ci,
    )
