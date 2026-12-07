from __future__ import annotations

import math
import re
from typing import Literal

from planner.ingest.models import Chunk
from planner.ingest.ocr_check import OcrPageResult
from planner.ingest.pdf import ExtractedBlock

CLAUSE_START_RE = re.compile(r"^\s*(\d+(?:\.\d+)*\.|\(\w{1,4}\)|Clause\s+\d+)")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

Piece = tuple[str, str, Literal["text", "ocr", "table"]]


def _update_section_path(stack: list[str], line: str) -> str:
    m = CLAUSE_START_RE.match(line)
    if not m:
        return " > ".join(stack) if stack else "preamble"
    marker = m.group(1).strip()
    if marker[0].isdigit():
        clean = marker.rstrip(".")
        depth = len(clean.split("."))
        while stack:
            top = stack[-1]
            if top[0].isdigit():
                if len(top.split(".")) >= depth:
                    stack.pop()
                else:
                    break
            else:
                stack.pop()
        stack.append(clean)
    elif marker.lower().startswith("clause"):
        stack.clear()
        stack.append(marker)
    else:
        while stack and not stack[-1][0].isdigit() and not stack[-1].lower().startswith("clause"):
            stack.pop()
        stack.append(marker)
    return " > ".join(stack)


def _split_long_piece(text: str, max_words: int = 350) -> list[str]:
    total_words = len(text.split())
    if total_words <= max_words:
        return [text]
    n_parts = math.ceil(total_words / max_words)
    target = math.ceil(total_words / n_parts)

    units = text.splitlines() if "\n" in text and SENTENCE_SPLIT_RE.split(text)[0] == text else SENTENCE_SPLIT_RE.split(text)
    if len(units) == 1:
        words = text.split()
        return [" ".join(words[i : i + target]) for i in range(0, len(words), target)]

    parts: list[str] = []
    cur: list[str] = []
    cur_words = 0
    joiner = "\n" if "\n" in text and SENTENCE_SPLIT_RE.split(text)[0] == text else " "

    for unit in units:
        w = len(unit.split())
        if w > max_words:
            if cur:
                parts.append(joiner.join(cur))
                cur, cur_words = [], 0
            words = unit.split()
            for i in range(0, len(words), target):
                parts.append(" ".join(words[i : i + target]))
            continue
        if cur_words + w > max_words or (cur_words >= target and cur):
            parts.append(joiner.join(cur))
            cur = [unit]
            cur_words = w
        else:
            cur.append(unit)
            cur_words += w
    if cur:
        parts.append(joiner.join(cur))

    if len(parts) >= 2 and len(parts[-1].split()) < 40:
        if len(parts[-2].split()) + len(parts[-1].split()) <= max_words:
            parts[-2] = f"{parts[-2]}{joiner}{parts[-1]}"
            parts.pop()
        else:
            combined_words = f"{parts[-2]}{joiner}{parts[-1]}".split()
            mid = len(combined_words) // 2
            parts[-2] = " ".join(combined_words[:mid])
            parts[-1] = " ".join(combined_words[mid:])
    return parts


def _split_clause_pieces(
    text: str,
    stack: list[str],
    source: Literal["text", "ocr"],
) -> list[Piece]:
    pieces: list[Piece] = []
    cur_lines: list[str] = []
    cur_section = " > ".join(stack) if stack else "preamble"

    for line in text.splitlines():
        if CLAUSE_START_RE.match(line):
            if cur_lines:
                pieces.append((cur_section, "\n".join(cur_lines).strip(), source))
                cur_lines = []
            cur_section = _update_section_path(stack, line)
        cur_lines.append(line)

    if cur_lines:
        pieces.append((cur_section, "\n".join(cur_lines).strip(), source))
    return [(sec, txt, src) for sec, txt, src in pieces if txt]


def _merge_short_pieces(pieces: list[Piece], min_words: int = 40) -> list[Piece]:
    merged: list[Piece] = []
    pending: list[Piece] = []

    for sec, txt, src in pieces:
        if pending:
            p_sec, p_txt, _ = pending.pop()
            txt = f"{p_txt}\n{txt}"
            if sec == "preamble" and p_sec != "preamble":
                sec = p_sec
        if len(txt.split()) < min_words:
            if merged:
                prev_sec, prev_txt, prev_src = merged[-1]
                merged[-1] = (prev_sec, f"{prev_txt}\n{txt}", prev_src)
            else:
                pending.append((sec, txt, src))
        else:
            merged.append((sec, txt, src))

    if pending:
        p_sec, p_txt, p_src = pending[0]
        if merged:
            prev_sec, prev_txt, prev_src = merged[-1]
            merged[-1] = (prev_sec, f"{prev_txt}\n{p_txt}", prev_src)
        else:
            merged.append((p_sec, p_txt, p_src))
    return merged


def chunk_document(
    doc_id: str,
    cite_file: str,
    status: Literal["in_force", "superseded", "subordinate"],
    pages: list[tuple[int, list[ExtractedBlock]]],
    ocr_by_page: dict[int, OcrPageResult],
) -> list[Chunk]:
    """Chunk extracted pages and OCR additions into clause-aligned Chunks."""
    chunks: list[Chunk] = []
    stack: list[str] = []
    blocks_by_page = {p: blks for p, blks in pages}
    all_pages = sorted(set(blocks_by_page) | set(ocr_by_page))

    for page_no in all_pages:
        raw_pieces: list[Piece] = []
        ocr_res = ocr_by_page.get(page_no)

        if ocr_res and ocr_res.replace_page:
            raw_pieces.extend(_split_clause_pieces(ocr_res.text, stack, "ocr"))
        else:
            for blk in blocks_by_page.get(page_no, []):
                if blk.source == "text":
                    raw_pieces.extend(_split_clause_pieces(blk.text, stack, "text"))
                else:
                    sec = " > ".join(stack) if stack else "preamble"
                    raw_pieces.append((sec, blk.text, "table"))
            if ocr_res and ocr_res.text.strip():
                sec = " > ".join(stack) if stack else "preamble"
                raw_pieces.append((sec, ocr_res.text.strip(), "ocr"))

        merged = _merge_short_pieces(raw_pieces)
        page_items: list[Piece] = []
        for sec, txt, src in merged:
            for sub in _split_long_piece(txt):
                if sub.strip():
                    page_items.append((sec, sub.strip(), src))

        for idx, (sec, txt, src) in enumerate(page_items, start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-p{page_no:03d}-{idx:03d}",
                    doc_id=doc_id,
                    document=cite_file,
                    page=page_no,
                    section_path=sec,
                    text=txt,
                    source=src,
                    status=status,
                )
            )
    return chunks
