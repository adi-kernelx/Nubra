from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

import pymupdf

BARE_PAGE_RE = re.compile(r"^\s*(?:Page\s+\d+(?:\s+of\s+\d+)?|\d{1,3})\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class ExtractedBlock:
    text: str
    source: Literal["text", "table"]


@dataclass(frozen=True)
class CharCounts:
    deleted: int
    kept: int


def _norm_line(line: str) -> str:
    return " ".join(line.split())


def is_char_deleted(
    char_bbox: tuple[float, float, float, float],
    thin_lines: list[tuple[float, float, float]],
) -> bool:
    x0, y0, x1, y1 = char_bbox
    height = y1 - y0
    if height <= 0:
        return False
    cx = (x0 + x1) / 2.0
    for lx0, lx1, ly in thin_lines:
        if lx0 <= cx <= lx1 and 0.35 <= (ly - y0) / height <= 0.75:
            return True
    return False


def _in_any_rect(bbox: tuple[float, float, float, float], rects: list[pymupdf.Rect]) -> bool:
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    return any(r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1 for r in rects)


def _extract_tables(page: pymupdf.Page) -> tuple[list[ExtractedBlock], list[pymupdf.Rect]]:
    blocks: list[ExtractedBlock] = []
    rects: list[pymupdf.Rect] = []
    for tab in page.find_tables().tables:
        rects.append(pymupdf.Rect(tab.bbox))
        lines: list[str] = []
        for row in tab.extract() or []:
            cells = [" ".join((c or "").split()) for c in row]
            if any(any(ch.isalnum() for ch in c) for c in cells):
                lines.append(" | ".join(cells))
        if lines:
            blocks.append(ExtractedBlock(text="\n".join(lines), source="table"))
    return blocks, rects


def _extract_page_lines(
    page: pymupdf.Page,
    table_rects: list[pymupdf.Rect],
    redline: bool,
) -> tuple[list[str], CharCounts]:
    thin_lines = (
        [
            (d["rect"].x0, d["rect"].x1, (d["rect"].y0 + d["rect"].y1) / 2.0)
            for d in page.get_drawings()
            if d["rect"].height < 2.5
        ]
        if redline
        else []
    )
    raw = page.get_text("rawdict")
    lines_out: list[str] = []
    deleted = 0
    kept = 0

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            ly0, ly1 = line["bbox"][1], line["bbox"][3]
            rel_lines = [t for t in thin_lines if ly0 - 1.0 <= t[2] <= ly1 + 1.0]
            kept_chars: list[str] = []
            for span in line.get("spans", []):
                for ch in span.get("chars", []):
                    cb = tuple(ch["bbox"])
                    if redline and is_char_deleted(cb, rel_lines):
                        deleted += 1
                        continue
                    kept += 1
                    if not _in_any_rect(cb, table_rects):
                        kept_chars.append(ch.get("c", ""))
            joined = "".join(kept_chars).strip()
            if joined:
                lines_out.append(joined)

    return lines_out, CharCounts(deleted=deleted, kept=kept)


def filter_boilerplate_lines(lines: list[str], patterns: list[re.Pattern[str]]) -> list[str]:
    return [
        ln for ln in lines
        if ln.strip() and not any(p.search(ln.strip()) for p in patterns)
    ]


def _filter_pages(
    raw_pages: list[tuple[int, list[str], list[ExtractedBlock]]],
    patterns: list[re.Pattern[str]],
) -> list[tuple[int, list[ExtractedBlock]]]:
    n_pages = len(raw_pages)
    line_pages: Counter[str] = Counter()
    for _, lines, _ in raw_pages:
        line_pages.update({_norm_line(ln) for ln in lines if _norm_line(ln)})

    repeated = {
        ln for ln, cnt in line_pages.items()
        if n_pages >= 2 and cnt >= 2 and cnt > n_pages * 0.5
    }

    cleaned: list[tuple[int, list[ExtractedBlock]]] = []
    for page_no, lines, table_blocks in raw_pages:
        kept_lines = [
            ln for ln in lines
            if _norm_line(ln) not in repeated and not BARE_PAGE_RE.match(_norm_line(ln))
        ]
        kept_lines = filter_boilerplate_lines(kept_lines, patterns)
        blocks: list[ExtractedBlock] = []
        if kept_lines:
            blocks.append(ExtractedBlock(text="\n".join(kept_lines), source="text"))
        for tb in table_blocks:
            tb_lines = filter_boilerplate_lines(tb.text.splitlines(), patterns)
            if tb_lines:
                blocks.append(ExtractedBlock(text="\n".join(tb_lines), source="table"))
        cleaned.append((page_no, blocks))
    return cleaned


def extract_pdf_with_stats(
    path: Path | str,
    doc_id: str,
    *,
    redline: bool = False,
    boilerplate_patterns: list[str] | None = None,
    page_numbers: set[int] | None = None,
) -> tuple[list[tuple[int, list[ExtractedBlock]]], dict[int, CharCounts], int]:
    """Extract per-page text and tables with optional per-char redline removal."""
    _ = doc_id
    patterns = [re.compile(p) for p in (boilerplate_patterns or [])]
    doc = pymupdf.open(str(path))
    raw_pages: list[tuple[int, list[str], list[ExtractedBlock]]] = []
    char_stats: dict[int, CharCounts] = {}
    skipped = 0

    try:
        for idx in range(len(doc)):
            page_no = idx + 1
            if page_numbers is not None and page_no not in page_numbers:
                continue
            page = doc[idx]
            if len(page.get_text("text").split()) < 5:
                skipped += 1
                continue
            table_blocks, table_rects = _extract_tables(page)
            lines, counts = _extract_page_lines(page, table_rects, redline=redline)
            char_stats[page_no] = counts
            raw_pages.append((page_no, lines, table_blocks))
    finally:
        doc.close()

    return _filter_pages(raw_pages, patterns), char_stats, skipped


def extract_pdf(
    path: Path | str,
    doc_id: str,
    *,
    redline: bool = False,
    boilerplate_patterns: list[str] | None = None,
) -> list[tuple[int, list[ExtractedBlock]]]:
    """Extract per-page blocks as (page_no, blocks)."""
    pages, _, _ = extract_pdf_with_stats(
        path, doc_id, redline=redline, boilerplate_patterns=boilerplate_patterns
    )
    return pages
