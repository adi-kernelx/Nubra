from __future__ import annotations

from collections.abc import Iterable
import random
from typing import Any

import numpy as np
from rapidfuzz import fuzz

from planner.api.schemas import EvalWeightsCfg, PlanResponse
from planner.ingest.models import Chunk
from planner.pipeline.grounding import _normalize


def key_point_recall(covered_flags: list[bool], total: int) -> float:
    """Compute fraction of expected key points covered by the answer (1.0 when total is 0)."""
    if total <= 0:
        return 1.0
    covered = sum(1 for flag in covered_flags[:total] if flag)
    return covered / total


def build_norm_page_texts(chunks: Iterable[Chunk], active: set[str]) -> dict[tuple[str, int], str]:
    """Concatenate and normalise chunk text per active (doc_id, page) for equivalent-citation matching.

    Why: the same rule text appears in several in-force documents (e.g. a SEBI circular repeated inside
    an NSE consolidated circular), so citing any active page containing the rule must match.
    """
    raw_by_page: dict[tuple[str, int], list[str]] = {}
    for ch in chunks:
        if ch.doc_id in active:
            raw_by_page.setdefault((ch.doc_id, ch.page), []).append(ch.text)
    return {key: _normalize(" ".join(parts)) for key, parts in raw_by_page.items()}


def equivalent_pages_for_citation(
    expected_cit: dict[str, Any],
    norm_page_texts: dict[tuple[str, int], str],
    active: set[str],
    amenders_by_doc: dict[str, list[str]],
) -> set[tuple[str, int]]:
    """Precompute all (doc, page) pairs equivalent to one expected citation.

    Why: the same rule text appears in several in-force documents, so an answer citing another active
    (doc, page) with the same normalised quote, or citing an active amending document page with
    rapidfuzz partial_ratio >= 85 against the quote, is substantively equivalent.
    """
    exp_doc = str(expected_cit["doc"])
    exp_page = int(expected_cit["page"])
    equiv: set[tuple[str, int]] = {(exp_doc, exp_page)}
    norm_q = _normalize(str(expected_cit.get("quote", "")))
    if not norm_q:
        return equiv

    amender_docs = set(amenders_by_doc.get(exp_doc, []))
    for (doc_id, page), page_text in norm_page_texts.items():
        if doc_id not in active:
            continue
        if norm_q in page_text:
            equiv.add((doc_id, page))
        elif doc_id in amender_docs and fuzz.partial_ratio(norm_q, page_text) >= 85.0:
            equiv.add((doc_id, page))
    return equiv


def precompute_equivalent_pages(
    expected: list[dict[str, Any]],
    norm_page_texts: dict[tuple[str, int], str],
    active: set[str],
    amenders_by_doc: dict[str, list[str]],
) -> list[set[tuple[str, int]]]:
    """Precompute equivalent (doc, page) sets once per scenario because the same rule text appears in several in-force documents."""
    return [
        equivalent_pages_for_citation(exp, norm_page_texts, active, amenders_by_doc)
        for exp in expected
    ]


def _cited_doc_pages(answer: PlanResponse) -> set[tuple[str, int]]:
    pairs: set[tuple[str, int]] = set()
    for item in answer.plan:
        for cit in item.citations:
            pairs.add((cit.document.split("_", 1)[0], cit.page))
    for item in answer.not_allowed:
        for cit in item.citations:
            pairs.add((cit.document.split("_", 1)[0], cit.page))
    return pairs


def citation_recall(
    answer: PlanResponse,
    expected: list[dict[str, Any]],
    equivalent_pages: list[set[tuple[str, int]]] | None = None,
) -> float:
    """Compute fraction of expected citations matched in plan/not_allowed, including equivalent pages.

    Why: the same rule text appears in several in-force documents, so precomputed equivalent_pages
    allow matching other active documents containing the same rule or amending pages.
    """
    if not expected:
        return 1.0
    present = _cited_doc_pages(answer)
    if equivalent_pages is not None:
        hits = sum(1 for equiv in equivalent_pages if any(pair in present for pair in equiv))
    else:
        hits = sum(1 for exp in expected if (str(exp["doc"]), int(exp["page"])) in present)
    return hits / len(expected)


def category_score(
    answer: PlanResponse,
    expected_not_allowed: list[str],
    not_allowed_found: list[bool],
    expected_open_questions: list[str],
    open_questions_found: list[bool],
    forbidden_docs: list[str],
) -> float:
    """Compute mean of applicable category checks (not_allowed, open_questions); returns 0.0 if any forbidden doc is cited."""
    cited_docs = {doc for doc, _ in _cited_doc_pages(answer)}
    if any(str(fdoc) in cited_docs for fdoc in forbidden_docs):
        return 0.0

    checks: list[bool] = []
    for idx in range(len(expected_not_allowed)):
        checks.append(bool(not_allowed_found[idx]) if idx < len(not_allowed_found) else False)
    for idx in range(len(expected_open_questions)):
        checks.append(bool(open_questions_found[idx]) if idx < len(open_questions_found) else False)
    if not checks:
        return 1.0
    return sum(1 for ok in checks if ok) / len(checks)


def hallucination_stats(claim_supported_flags: list[bool], has_citation_flags: list[bool]) -> tuple[int, int]:
    """Return (unsupported_claims, total_claims); any claim lacking citations is counted as unsupported."""
    total = len(has_citation_flags)
    unsupported = 0
    for idx, has_cit in enumerate(has_citation_flags):
        supported = bool(claim_supported_flags[idx]) if idx < len(claim_supported_flags) else False
        if not has_cit or not supported:
            unsupported += 1
    return unsupported, total


def hallucination_rate(claim_supported_flags: list[bool], has_citation_flags: list[bool]) -> float:
    """Compute unsupported_claims / total_claims (0.0 when there are no claims); uncited claims count as unsupported."""
    unsupported, total = hallucination_stats(claim_supported_flags, has_citation_flags)
    if total == 0:
        return 0.0
    return unsupported / total


def quality_score(
    kp_recall: float,
    cit_recall: float,
    cat_score: float,
    halluc_rate: float,
    weights: EvalWeightsCfg | dict[str, float] | None = None,
) -> float:
    """Compute weighted scenario quality score: w_kp*kp + w_cit*cit + w_cat*cat + w_hall*(1 - halluc)."""
    if isinstance(weights, dict):
        w = EvalWeightsCfg.model_validate(weights)
    else:
        w = weights or EvalWeightsCfg()
    return (
        w.key_points * kp_recall
        + w.citations * cit_recall
        + w.category * cat_score
        + w.hallucination * (1.0 - halluc_rate)
    )


def bootstrap_mean_ci(
    values: list[float],
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) 95% bootstrap confidence interval using fixed random seed."""
    if not values:
        return 0.0, 0.0, 0.0
    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        return mean_val, mean_val, mean_val
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    low_idx = int(0.025 * (n_resamples - 1))
    high_idx = int(0.975 * (n_resamples - 1))
    return mean_val, means[low_idx], means[high_idx]


def aggregate_metrics(scenario_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-scenario evaluation records into summary quality, micro hallucination, cost, and latency stats.

    A scenario whose plan request failed (no answer) is a system failure: it scores 0 on quality,
    key-point recall, citation recall and category. A scenario whose answer exists but whose judge
    call failed cannot be scored; it is excluded from the quality metrics and counted in
    ``judge_failed``. Cost and latency are taken from every answered scenario.
    """
    n_total = len(scenario_results)
    plan_failed = [r for r in scenario_results if r.get("answer") is None]
    answered = [r for r in scenario_results if r.get("answer") is not None]
    judge_failed = sum(1 for r in answered if r.get("judge_failed"))
    scored = [r for r in answered if not r.get("judge_failed") and r.get("metrics") is not None]
    n_quality = len(scored) + len(plan_failed)
    base = {
        "n_scenarios": n_total,
        "n_scored": len(scored),
        "plan_failed": len(plan_failed),
        "judge_failed": judge_failed,
        "success_rate": round(len(answered) / n_total, 4) if n_total else 0.0,
    }
    if n_quality == 0:
        return {
            **base,
            "quality_mean": 0.0,
            "quality_ci_low": 0.0,
            "quality_ci_high": 0.0,
            "key_point_recall_mean": 0.0,
            "citation_recall_mean": 0.0,
            "category_mean": 0.0,
            "hallucination_rate_micro": 0.0,
            "cost_usd_mean": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
        }
    zeros = [0.0] * len(plan_failed)
    qualities = [float(r["metrics"]["quality"]) for r in scored] + zeros
    q_mean, q_lo, q_hi = bootstrap_mean_ci(qualities, n_resamples=1000, seed=0)
    kps = [float(r["metrics"]["key_point_recall"]) for r in scored] + zeros
    cits = [float(r["metrics"]["citation_recall"]) for r in scored] + zeros
    cats = [float(r["metrics"]["category"]) for r in scored] + zeros
    tot_unsup = sum(int(r["metrics"]["unsupported_claims"]) for r in scored)
    tot_claims = sum(int(r["metrics"]["total_claims"]) for r in scored)
    costs = [float(r["answer"]["usage"]["cost_usd"]) for r in answered]
    latencies = [float(r["answer"]["usage"]["latency_ms"]) for r in answered]

    return {
        **base,
        "quality_mean": round(q_mean, 4),
        "quality_ci_low": round(q_lo, 4),
        "quality_ci_high": round(q_hi, 4),
        "key_point_recall_mean": round(sum(kps) / len(kps), 4),
        "citation_recall_mean": round(sum(cits) / len(cits), 4),
        "category_mean": round(sum(cats) / len(cats), 4),
        "hallucination_rate_micro": round((tot_unsup / tot_claims) if tot_claims else 0.0, 4),
        "cost_usd_mean": round(sum(costs) / len(costs), 6) if costs else 0.0,
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
    }
