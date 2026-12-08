from __future__ import annotations

from datetime import date
import logging

from pydantic import BaseModel
from rapidfuzz import fuzz

from planner.api.schemas import (
    CitationOut,
    DraftCitation,
    DraftOutput,
    NotAllowedItemOut,
    OpenQuestionOut,
    PlanItemOut,
)
from planner.corpus import DocMeta, active_docs
from planner.ingest.models import Chunk

logger = logging.getLogger(__name__)

_CHAR_TRANSLATE = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
}


class GroundingReport(BaseModel):
    citations_in: int = 0
    dropped_unknown_id: int = 0
    dropped_inactive: int = 0
    dropped_quote: int = 0
    snapped: int = 0
    items_removed: int = 0


class GroundedAnswer(BaseModel):
    plan: list[PlanItemOut]
    not_allowed: list[NotAllowedItemOut]
    open_questions: list[OpenQuestionOut]


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    out: list[str] = []
    idx_map: list[int] = []
    in_space = True
    for i, ch in enumerate(text):
        mapped = _CHAR_TRANSLATE.get(ch, ch).lower()
        if mapped.isspace():
            if not in_space:
                out.append(" ")
                idx_map.append(i)
                in_space = True
        else:
            out.append(mapped)
            idx_map.append(i)
            in_space = False
    if out and out[-1] == " ":
        out.pop()
        idx_map.pop()
    return "".join(out), idx_map


def _normalize(text: str) -> str:
    norm, _ = _normalize_with_map(text)
    return norm


def ground_citation(
    cit: DraftCitation,
    id_map: dict[str, Chunk],
    active: set[str],
    report: GroundingReport,
) -> CitationOut | None:
    report.citations_in += 1
    chunk = id_map.get(cit.id)
    if chunk is None:
        report.dropped_unknown_id += 1
        logger.info("Dropped citation with unknown id=%s", cit.id)
        return None
    if chunk.doc_id not in active:
        report.dropped_inactive += 1
        logger.info("Dropped citation from inactive doc=%s id=%s", chunk.doc_id, cit.id)
        return None

    norm_q = _normalize(cit.quote)
    if not norm_q:
        report.dropped_quote += 1
        logger.info("Dropped empty quote for id=%s", cit.id)
        return None

    norm_chunk, idx_map = _normalize_with_map(chunk.text)
    pos = norm_chunk.find(norm_q)
    if pos != -1:
        exact = chunk.text[idx_map[pos] : idx_map[pos + len(norm_q) - 1] + 1]
        return CitationOut(document=chunk.document, page=chunk.page, quote=" ".join(exact.split()))

    align = fuzz.partial_ratio_alignment(norm_q, norm_chunk)
    if align is not None and align.score >= 92.0 and align.dest_end > align.dest_start:
        report.snapped += 1
        d_start = max(0, align.dest_start - align.src_start)
        d_end = min(len(norm_chunk), align.dest_end + (len(norm_q) - align.src_end))
        o_start = idx_map[d_start]
        o_end = idx_map[d_end - 1] + 1
        while o_start > 0 and chunk.text[o_start - 1].isalnum():
            o_start -= 1
        while o_end < len(chunk.text) and chunk.text[o_end].isalnum():
            o_end += 1
        snapped = chunk.text[o_start:o_end]
        return CitationOut(document=chunk.document, page=chunk.page, quote=" ".join(snapped.split()))

    report.dropped_quote += 1
    logger.info("Dropped mismatched quote for id=%s (score=%.1f)", cit.id, align.score if align else 0.0)
    return None


def ground(
    draft: DraftOutput,
    id_map: dict[str, Chunk],
    as_of: date,
    corpus: dict[str, DocMeta] | None = None,
) -> tuple[GroundedAnswer, GroundingReport]:
    active = active_docs(as_of, corpus)
    report = GroundingReport()

    plan_out: list[PlanItemOut] = []
    for item in draft.plan:
        cits = [c for raw in item.citations if (c := ground_citation(raw, id_map, active, report)) is not None]
        if cits:
            plan_out.append(PlanItemOut(step=item.step, why=item.why, citations=cits))
        else:
            report.items_removed += 1
            logger.info("Removed plan item with 0 citations: %s", item.step)

    not_allowed_out: list[NotAllowedItemOut] = []
    for item in draft.not_allowed:
        cits = [c for raw in item.citations if (c := ground_citation(raw, id_map, active, report)) is not None]
        if cits:
            not_allowed_out.append(NotAllowedItemOut(what=item.what, alternative=item.alternative, citations=cits))
        else:
            report.items_removed += 1
            logger.info("Removed not_allowed item with 0 citations: %s", item.what)

    return GroundedAnswer(plan=plan_out, not_allowed=not_allowed_out, open_questions=draft.open_questions), report
