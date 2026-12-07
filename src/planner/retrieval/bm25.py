from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np

TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|[a-z0-9]+")
STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "shall",
        "should",
        "that",
        "the",
        "their",
        "these",
        "this",
        "to",
        "was",
        "were",
        "which",
        "will",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOP_WORDS]


class BM25Index:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.n_docs = len(docs)
        self.k1 = k1
        self.b = b
        self.doc_len = np.zeros(self.n_docs, dtype=np.float32)
        postings_raw: dict[str, list[tuple[int, int]]] = {}

        for idx, text in enumerate(docs):
            tokens = tokenize(text)
            self.doc_len[idx] = len(tokens)
            counts = Counter(tokens)
            for term, tf in counts.items():
                postings_raw.setdefault(term, []).append((idx, tf))

        self.avgdl = float(self.doc_len.mean()) if self.n_docs > 0 else 1.0
        if self.avgdl <= 0.0:
            self.avgdl = 1.0

        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idf: dict[str, float] = {}
        for term, entries in postings_raw.items():
            df = len(entries)
            self.idf[term] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            doc_ids = np.array([e[0] for e in entries], dtype=np.int32)
            tfs = np.array([e[1] for e in entries], dtype=np.float32)
            self.postings[term] = (doc_ids, tfs)

    def search(
        self,
        query: str,
        allowed_mask: np.ndarray | None = None,
        top_k: int = 30,
    ) -> list[tuple[int, float]]:
        if self.n_docs == 0:
            return []
        scores = np.zeros(self.n_docs, dtype=np.float32)
        norm_len = 1.0 - self.b + self.b * (self.doc_len / self.avgdl)

        for term in tokenize(query):
            posting = self.postings.get(term)
            if posting is None:
                continue
            doc_ids, tfs = posting
            idf = self.idf[term]
            denom = tfs + self.k1 * norm_len[doc_ids]
            scores[doc_ids] += idf * (tfs * (self.k1 + 1.0)) / denom

        if allowed_mask is not None:
            scores = np.where(allowed_mask, scores, 0.0)

        pos_idx = np.flatnonzero(scores > 0.0)
        if len(pos_idx) == 0:
            return []
        order = pos_idx[np.argsort(-scores[pos_idx], kind="mergesort")[:top_k]]
        return [(int(i), float(scores[i])) for i in order]
