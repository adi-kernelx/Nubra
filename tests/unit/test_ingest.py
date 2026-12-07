from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from planner.ingest.chunker import chunk_document
from planner.ingest.models import Chunk, load_corpus
from planner.ingest.pdf import extract_pdf, extract_pdf_with_stats


def _load_processed_chunks() -> list[Chunk]:
    path = Path("data/processed/chunks.jsonl")
    return [
        Chunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_doc16_page5_redline_text() -> None:
    pdf_path = Path("data/raw/16_SEBI_2026-06_Trading-Software-and-2FA.pdf")
    _, stats, _ = extract_pdf_with_stats(pdf_path, "16", redline=True, page_numbers={5})
    assert stats[5].deleted >= 10

    page5_chunks = [c for c in _load_processed_chunks() if c.doc_id == "16" and c.page == 5]
    assert page5_chunks
    page5_text = "\n".join(c.text for c in page5_chunks)
    assert "Laying down the" in page5_text
    assert "The Stock Exchange must" not in page5_text


def test_non_redline_docs_zero_deleted_chars() -> None:
    corpus = load_corpus("config/corpus.yaml")
    report = json.loads(Path("data/processed/ingest_report.json").read_text(encoding="utf-8"))
    for doc_cfg in corpus.documents:
        if not doc_cfg.redline:
            assert report[doc_cfg.id]["deleted_redline_chars"] == 0

    _, stats, _ = extract_pdf_with_stats(
        Path("data/raw/13_SEBI_RA-Regulations_as-of-2025-11-25.pdf"),
        "13",
        redline=False,
        page_numbers={1},
    )
    assert stats[1].deleted == 0


def test_no_chunk_under_15_words_unless_only_on_page() -> None:
    by_page: dict[tuple[str, int], list[Chunk]] = defaultdict(list)
    for chunk in _load_processed_chunks():
        by_page[(chunk.doc_id, chunk.page)].append(chunk)

    for page_chunks in by_page.values():
        if len(page_chunks) > 1:
            for chunk in page_chunks:
                assert len(chunk.text.split()) >= 15, f"{chunk.chunk_id} too short"


def test_no_chunk_contains_toll_free_no() -> None:
    for chunk in _load_processed_chunks():
        assert "Toll Free No" not in chunk.text


def test_doc03_page4_contains_tech_savvy_retail_investors() -> None:
    p4_chunks = [c for c in _load_processed_chunks() if c.doc_id == "03" and c.page == 4]
    assert p4_chunks
    assert all(c.source == "ocr" for c in p4_chunks)
    assert "Tech savvy retail investors" in "\n".join(c.text for c in p4_chunks)


def test_chunks_have_valid_pages_and_non_empty_text() -> None:
    chunks = _load_processed_chunks()
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.page >= 1
        assert chunk.text.strip() != ""


def test_chunk_ids_are_unique() -> None:
    chunks = _load_processed_chunks()
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_document_matches_cite_file() -> None:
    corpus = load_corpus("config/corpus.yaml")
    cite_by_id = {d.id: d.cite_file for d in corpus.documents}
    for chunk in _load_processed_chunks():
        assert chunk.document == cite_by_id[chunk.doc_id]


def test_corpus_loads_and_supersession() -> None:
    corpus = load_corpus("config/corpus.yaml")
    by_id = {d.id: d for d in corpus.documents}
    assert len(by_id) == 16
    assert by_id["10"].status == "superseded"
    assert by_id["13"].status == "superseded"
    assert "10" in by_id["11"].supersedes
    assert "13" in by_id["14"].supersedes


def test_docs_06_and_07_produce_chunks() -> None:
    chunks = _load_processed_chunks()
    assert any(c.doc_id == "06" for c in chunks)
    assert any(c.doc_id == "07" for c in chunks)


def test_chunking_is_deterministic() -> None:
    pdf_path = Path("data/raw/05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf")
    pages1 = extract_pdf(pdf_path, "05")
    pages2 = extract_pdf(pdf_path, "05")
    chunks1 = chunk_document("05", pdf_path.name, "in_force", pages1, {})
    chunks2 = chunk_document("05", pdf_path.name, "in_force", pages2, {})
    assert [c.model_dump() for c in chunks1] == [c.model_dump() for c in chunks2]
