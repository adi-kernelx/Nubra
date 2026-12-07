from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pymupdf
from rapidfuzz import fuzz
from rapidocr_onnxruntime import RapidOCR

from planner.ingest.pdf import filter_boilerplate_lines

_OCR_ENGINE: RapidOCR | None = None


@dataclass(frozen=True)
class OcrPageResult:
    replace_page: bool
    text: str


def _get_ocr() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _largest_image_fraction(page: pymupdf.Page) -> float:
    page_area = float(page.rect.width * page.rect.height)
    if page_area <= 0:
        return 0.0
    max_frac = 0.0
    for info in page.get_image_info():
        rect = pymupdf.Rect(info["bbox"]) & page.rect
        frac = float(rect.width * rect.height) / page_area
        if frac > max_frac:
            max_frac = frac
    return max_frac


def _ocr_page_lines(page: pymupdf.Page) -> list[str]:
    pix = page.get_pixmap(dpi=200)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    result, _ = _get_ocr()(img)
    if not result:
        return []
    ordered = sorted(
        result,
        key=lambda item: (
            round(min(pt[1] for pt in item[0]) / 12),
            min(pt[0] for pt in item[0]),
        ),
    )
    return [str(item[1]).strip() for item in ordered if len(item) >= 2 and str(item[1]).strip()]


def check_pdf_ocr(
    path: Path | str,
    doc_id: str,
    extracted_by_page: dict[int, str],
    ocr_dir: Path | str = Path("data/ocr"),
    boilerplate_patterns: list[str] | None = None,
) -> dict[int, OcrPageResult]:
    """Run RapidOCR on doc 03 and pages with >20% image area; replace page if OCR adds >10% words."""
    out_dir = Path(ocr_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patterns = [re.compile(p) for p in (boilerplate_patterns or [])]
    results: dict[int, OcrPageResult] = {}

    doc = pymupdf.open(str(path))
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            page_no = idx + 1
            if doc_id != "03" and _largest_image_fraction(page) <= 0.20:
                continue

            raw_ocr_lines = _ocr_page_lines(page)
            full_ocr_text = "\n".join(raw_ocr_lines)
            (out_dir / f"{doc_id}_p{page_no}_full.txt").write_text(
                full_ocr_text + ("\n" if full_ocr_text else ""),
                encoding="utf-8",
            )

            extracted_text = extracted_by_page.get(page_no, page.get_text("text"))
            ext_words = len(extracted_text.split())
            ocr_lines = filter_boilerplate_lines(raw_ocr_lines, patterns)
            ocr_words = sum(len(line.split()) for line in ocr_lines)
            norm_extracted = _normalize(extracted_text)

            missing: list[str] = []
            for line in ocr_lines:
                norm_line = _normalize(line)
                if len(norm_line) >= 20 and fuzz.partial_ratio(norm_line, norm_extracted) < 90:
                    missing.append(line)

            replace_page = ocr_words > 1.10 * ext_words
            print(
                f"OCR check {doc_id} p{page_no}: extracted_words={ext_words} "
                f"ocr_words={ocr_words} missing_lines={len(missing)} replace={replace_page}"
            )

            if replace_page:
                results[page_no] = OcrPageResult(replace_page=True, text="\n".join(ocr_lines))
            elif missing:
                joined = "\n".join(missing)
                (out_dir / f"{doc_id}_p{page_no}.txt").write_text(joined + "\n", encoding="utf-8")
                results[page_no] = OcrPageResult(replace_page=False, text=joined)
    finally:
        doc.close()

    return results
