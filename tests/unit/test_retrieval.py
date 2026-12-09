from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re

from planner.corpus import active_docs, load_corpus
from planner.ingest.models import Chunk
from planner.retrieval.bm25 import BM25Index
from planner.retrieval.retriever import Retriever, rrf_fuse


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_active_docs_2026_12_09() -> None:
    active = active_docs(date(2026, 12, 9))
    assert "10" not in active
    assert "13" not in active
    assert "11" in active
    assert "14" in active
    assert "09" in active


def test_active_docs_2025_12_01() -> None:
    active = active_docs(date(2025, 12, 1))
    assert "13" in active
    assert "14" not in active
    assert "11" not in active


def test_bm25_ranks_exact_rare_term_first() -> None:
    docs = [
        "Stock brokers must comply with standard trading guidelines and risk checks.",
        "The specific rare identifier zq99xk77 applies to this compliance rule.",
        "General exchange circular on trading software and API registration.",
    ]
    idx = BM25Index(docs)
    hits = idx.search("zq99xk77", top_k=3)
    assert hits and hits[0][0] == 1


def test_rrf_identical_lists_preserves_order() -> None:
    lst = [(4, 0.9), (1, 0.7), (9, 0.5), (2, 0.1)]
    fused = rrf_fuse([lst, lst], rrf_k=60)
    assert [idx for idx, _ in fused] == [4, 1, 9, 2]


def test_retriever_never_returns_inactive_document() -> None:
    retriever = Retriever()
    results = retriever.search(
        ["Market orders and institutional investor call recordings"],
        as_of=date(2026, 12, 9),
        use_dense=False,
        use_rerank=False,
    )
    assert results
    assert all(r.chunk.doc_id not in {"10", "13"} for r in results)

    corpus = load_corpus()
    active_2025 = active_docs(date(2025, 12, 1), corpus)
    results_2025 = retriever.search(
        ["institutional investor call recordings research analyst"],
        as_of=date(2025, 12, 1),
        use_dense=False,
        use_rerank=False,
    )
    assert results_2025
    assert all(r.chunk.doc_id in active_2025 for r in results_2025)


def test_expansion_adds_doc08_when_doc05_retrieved() -> None:
    retriever = Retriever()
    results = retriever.search(
        ["Annexure I algo provider empanelment criteria and operational modalities"],
        as_of=date(2026, 12, 9),
        use_dense=False,
        use_rerank=False,
        expand_amendments=True,
    )
    assert any(r.chunk.doc_id == "05" for r in results)
    assert any(r.chunk.doc_id == "08" and "amends 05" in r.reasons for r in results)


def test_gold_set_anchor_quotes_exist_on_expected_pages() -> None:
    chunks = [
        Chunk.model_validate_json(ln)
        for ln in Path("data/processed/chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    by_dp: dict[tuple[str, int], list[str]] = {}
    for ch in chunks:
        by_dp.setdefault((ch.doc_id, ch.page), []).append(_norm(ch.text))

    gold_lines = Path("eval/retrieval_gold.jsonl").read_text(encoding="utf-8").splitlines()
    gold = [json.loads(ln) for ln in gold_lines if ln.strip()]
    assert len(gold) == 20
    for item in gold:
        quote = _norm(item["anchor_quote"])
        matched = any(
            quote in text
            for exp in item["expected"]
            for text in by_dp.get((exp["doc"], exp["page"]), [])
        )
        assert matched, f"{item['id']} anchor_quote not found on {item['expected']}"


def test_activity_slots_every_query_contributes_top_chunk_when_space(tmp_path: Path) -> None:
    chunks = [
        Chunk(
            chunk_id=f"05-p00{i+1}-001",
            doc_id="05",
            document="05_test.pdf",
            page=i + 1,
            section_path=f"{i+1}",
            text=f"uniquekeyword{i} compliance requirement details for section {i}",
            source="text",
            status="in_force",
        )
        for i in range(10)
    ]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8")

    retriever = Retriever(chunks_path=chunks_path)
    # 1 scenario query + 6 analyze queries; with final_k=10 and activity_slots=6,
    # top (10-6)=4 come from main ranking and remaining 6 slots give all 6 analyze queries their top unseen chunk.
    queries = ["section compliance", "uniquekeyword4", "uniquekeyword5", "uniquekeyword6", "uniquekeyword7", "uniquekeyword8", "uniquekeyword9"]
    results = retriever.search(
        queries,
        as_of=date(2026, 12, 9),
        final_k=10,
        use_dense=False,
        use_rerank=False,
        expand_amendments=False,
        activity_slots=6,
    )
    returned_ids = {r.chunk.chunk_id for r in results}
    for i in range(4, 10):
        assert f"05-p00{i+1}-001" in returned_ids
