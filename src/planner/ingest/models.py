from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
import yaml


class AmendRef(BaseModel):
    doc: str
    paras: list[str] = Field(default_factory=list)


class CorpusDocument(BaseModel):
    id: str
    file: str
    cite_file: str
    issuer: Literal["SEBI", "NSE"]
    title: str
    date: str
    status: Literal["in_force", "superseded", "subordinate"]
    redline: bool = False
    supersedes: list[str] = Field(default_factory=list)
    amends: list[AmendRef] = Field(default_factory=list)
    precedence: int = Field(ge=1, le=4)
    notes: str


class CorpusConfig(BaseModel):
    boilerplate_patterns: list[str] = Field(default_factory=list)
    documents: list[CorpusDocument]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    document: str
    page: int = Field(ge=1)
    section_path: str
    text: str = Field(min_length=1)
    source: Literal["text", "ocr", "table"]
    status: Literal["in_force", "superseded", "subordinate"]


def load_corpus(path: str | Path = "config/corpus.yaml") -> CorpusConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return CorpusConfig.model_validate(raw)
