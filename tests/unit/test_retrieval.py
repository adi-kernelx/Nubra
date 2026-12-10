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


def test_dense_batch_embeds_all_queries_in_one_call(tmp_path: Path) -> None:
    import numpy as np

    chunks = [
        Chunk(
            chunk_id=f"05-p00{i+1}-001",
            doc_id="05",
            document="05_test.pdf",
            page=i + 1,
            section_path=f"{i+1}",
            text=f"topic{i} regulatory compliance obligation",
            source="text",
            status="in_force",
        )
        for i in range(3)
    ]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8")

    class StubEmbed:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]):
            self.calls.append(list(texts))
            return [np.ones(4, dtype=np.float32) for _ in texts]

    class StubDense:
        def __init__(self) -> None:
            self.model = StubEmbed()
            self.embeddings = np.ones((len(chunks), 4), dtype=np.float32) / 2.0

        def search_batch(self, queries, allowed_mask=None, top_k=30):
            from planner.retrieval.dense import DenseIndex
            return DenseIndex.search_batch(self, queries, allowed_mask, top_k)  # type: ignore[arg-type]

    retriever = Retriever(chunks_path=chunks_path)
    retriever._ensure_base()
    stub_dense = StubDense()
    retriever._dense = stub_dense  # type: ignore[assignment]
    retriever.search(
        ["q0", "q1", "q2", "q3"],
        as_of=date(2026, 12, 9),
        use_dense=True,
        use_rerank=False,
        expand_amendments=False,
    )
    assert len(stub_dense.model.calls) == 1
    assert len(stub_dense.model.calls[0]) == 4


def test_rerank_load_shedding_skips_slow_semaphore_and_counts(tmp_path: Path) -> None:
    import time
    import yaml

    chunks = [
        Chunk(
            chunk_id=f"05-p00{i+1}-001",
            doc_id="05",
            document="05_test.pdf",
            page=i + 1,
            section_path=f"{i+1}",
            text=f"algo api trading compliance section {i}",
            source="text",
            status="in_force",
        )
        for i in range(4)
    ]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8")
    pipeline_path = tmp_path / "pipeline.yaml"
    pipeline_path.write_text(
        yaml.safe_dump(
            {
                "retrieval": {
                    "rerank_max_concurrency": 1,
                    "rerank_max_wait_ms": 20,
                    "activity_slots": 0,
                }
            }
        ),
        encoding="utf-8",
    )

    class DummyReranker:
        def rerank(self, query, cands):
            return [0.5 for _ in cands]

    retriever = Retriever(chunks_path=chunks_path, pipeline_path=pipeline_path)
    retriever._ensure_base()
    retriever._reranker = DummyReranker()  # type: ignore[assignment]
    assert retriever._rerank_sem is not None
    # Hold the single semaphore slot so search sheds rerank after 20ms
    retriever._rerank_sem.acquire()
    try:
        t0 = time.perf_counter()
        results = retriever.search(
            ["algo api trading"],
            as_of=date(2026, 12, 9),
            use_dense=False,
            use_rerank=True,
            expand_amendments=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        retriever._rerank_sem.release()

    assert results
    assert all("rerank_shed" in r.reasons for r in results)
    assert retriever.rerank_shed_count == 1
    assert elapsed_ms < 500.0
