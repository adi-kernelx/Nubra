from __future__ import annotations

import json
from pathlib import Path
import re

from planner.ingest.models import Chunk


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _load_scenarios() -> list[dict]:
    lines = Path("eval/scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_scenarios_count_and_coverage() -> None:
    scenarios = _load_scenarios()
    assert len(scenarios) == 24
    ids = [s["id"] for s in scenarios]
    assert len(set(ids)) == 24

    dev_count = sum(1 for s in scenarios if s["split"] == "dev")
    holdout_count = sum(1 for s in scenarios if s["split"] == "holdout")
    assert dev_count == 18
    assert holdout_count == 6

    all_tags = [tag for s in scenarios for tag in s["tags"]]
    assert sum(1 for s in scenarios if "not_allowed" in s["tags"]) >= 4
    unsettled = [s for s in scenarios if "unsettled" in s["tags"]]
    assert len(unsettled) >= 4
    assert all(s.get("note") for s in unsettled)
    assert sum(1 for s in scenarios if "amended" in s["tags"]) >= 3
    for trap in ("trap_03", "trap_12", "trap_16"):
        assert trap in all_tags

    cited_docs = {c["doc"] for s in scenarios for c in s["expected_citations"]}
    for required_doc in ("01", "02", "03", "05", "06", "07", "08", "09", "11", "12", "14", "15", "16"):
        assert required_doc in cited_docs, f"Missing coverage for doc {required_doc}"
    assert any(c["doc"] == "03" and c["page"] == 4 for s in scenarios for c in s["expected_citations"])


def test_expected_quotes_appear_verbatim_in_chunks() -> None:
    chunks = [Chunk.model_validate_json(line) for line in Path("data/processed/chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_doc_page: dict[tuple[str, int], str] = {}
    for ch in chunks:
        key = (ch.doc_id, ch.page)
        by_doc_page[key] = (by_doc_page.get(key, "") + " " + _norm(ch.text)).strip()

    for sc in _load_scenarios():
        for cit in sc["expected_citations"]:
            quote = _norm(cit["quote"])
            assert len(quote.split()) <= 25, f"{sc['id']} quote too long: {quote}"
            key = (cit["doc"], cit["page"])
            assert key in by_doc_page, f"{sc['id']} missing page {key}"
            assert quote in by_doc_page[key], f"{sc['id']} quote not found on {key}: {quote!r}"
