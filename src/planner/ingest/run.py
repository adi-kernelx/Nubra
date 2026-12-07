from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf

from planner.ingest.chunker import chunk_document
from planner.ingest.models import Chunk, load_corpus
from planner.ingest.ocr_check import check_pdf_ocr
from planner.ingest.pdf import extract_pdf_with_stats


def _doc_pdf_path(doc_file: str, cite_file: str, raw_dir: Path, converted_dir: Path) -> Path:
    if doc_file.lower().endswith(".docx"):
        return converted_dir / cite_file
    return raw_dir / doc_file


def run_ingest(
    corpus_path: Path = Path("config/corpus.yaml"),
    raw_dir: Path = Path("data/raw"),
    converted_dir: Path = Path("data/converted"),
    ocr_dir: Path = Path("data/ocr"),
    out_dir: Path = Path("data/processed"),
) -> tuple[list[Chunk], dict[str, Any]]:
    """Run full ingestion across all configured documents."""
    corpus = load_corpus(corpus_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    ocr_dir.mkdir(parents=True, exist_ok=True)
    for old_ocr in ocr_dir.glob("*.txt"):
        old_ocr.unlink()

    all_chunks: list[Chunk] = []
    report: dict[str, Any] = {}

    for doc_cfg in corpus.documents:
        pdf_path = _doc_pdf_path(doc_cfg.file, doc_cfg.cite_file, raw_dir, converted_dir)
        pdf_doc = pymupdf.open(str(pdf_path))
        total_pages = len(pdf_doc)
        pdf_doc.close()

        pages, char_stats, skipped = extract_pdf_with_stats(
            pdf_path,
            doc_cfg.id,
            redline=doc_cfg.redline,
            boilerplate_patterns=corpus.boilerplate_patterns,
        )
        extracted_by_page = {
            page_no: "\n".join(b.text for b in blocks if b.source == "text")
            for page_no, blocks in pages
        }
        ocr_by_page = check_pdf_ocr(
            pdf_path,
            doc_cfg.id,
            extracted_by_page,
            ocr_dir=ocr_dir,
            boilerplate_patterns=corpus.boilerplate_patterns,
        )
        doc_chunks = chunk_document(
            doc_id=doc_cfg.id,
            cite_file=doc_cfg.cite_file,
            status=doc_cfg.status,
            pages=pages,
            ocr_by_page=ocr_by_page,
        )
        all_chunks.extend(doc_chunks)

        report[doc_cfg.id] = {
            "document": doc_cfg.cite_file,
            "pages": total_pages,
            "pages_skipped": skipped,
            "chunks": len(doc_chunks),
            "deleted_redline_chars": sum(s.deleted for s in char_stats.values()),
            "ocr_chunks": sum(1 for c in doc_chunks if c.source == "ocr"),
            "tables": sum(1 for c in doc_chunks if c.source == "table"),
        }

    chunks_path = out_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(chunk.model_dump_json() + "\n")

    report_path = out_dir / "ingest_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return all_chunks, report
