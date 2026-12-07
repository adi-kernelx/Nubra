from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
import yaml


class AmendRef(BaseModel):
    doc: str
    paras: list[str] = Field(default_factory=list)


class DocMeta(BaseModel):
    id: str
    file: str
    cite_file: str
    issuer: Literal["SEBI", "NSE"]
    title: str
    date: date
    status: Literal["in_force", "superseded", "subordinate"]
    redline: bool = False
    supersedes: list[str] = Field(default_factory=list)
    amends: list[AmendRef] = Field(default_factory=list)
    precedence: int = Field(ge=1, le=4)
    notes: str


def load_corpus(path: str | Path = "config/corpus.yaml") -> dict[str, DocMeta]:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    docs = [DocMeta.model_validate(item) for item in raw.get("documents", [])]
    return {doc.id: doc for doc in docs}


def active_docs(as_of: date, corpus: dict[str, DocMeta] | None = None) -> set[str]:
    docs = corpus if corpus is not None else load_corpus()
    superseded_dates: dict[str, list[date]] = {}
    for doc in docs.values():
        for target_id in doc.supersedes:
            superseded_dates.setdefault(target_id, []).append(doc.date)

    active: set[str] = set()
    for doc_id, doc in docs.items():
        if doc.date > as_of:
            continue
        if any(sup_date <= as_of for sup_date in superseded_dates.get(doc_id, [])):
            continue
        active.add(doc_id)
    return active


def amenders_of(
    doc_id: str,
    as_of: date,
    corpus: dict[str, DocMeta] | None = None,
) -> list[str]:
    docs = corpus if corpus is not None else load_corpus()
    active = active_docs(as_of, docs)
    return sorted(
        cand_id
        for cand_id in active
        if any(ref.doc == doc_id for ref in docs[cand_id].amends)
    )
