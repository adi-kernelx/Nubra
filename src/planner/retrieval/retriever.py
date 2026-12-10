from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import logging
from pathlib import Path
import threading

import numpy as np
from pydantic import BaseModel
import yaml

from planner.corpus import DocMeta, active_docs, amenders_of, load_corpus
from planner.ingest.models import Chunk
from planner.retrieval.bm25 import BM25Index
from planner.retrieval.dense import DenseIndex
from planner.retrieval.rerank import Reranker

logger = logging.getLogger(__name__)


class RetrievalSettings(BaseModel):
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    per_query_k: int = 30
    rrf_k: int = 60
    rerank_candidates: int = 24
    rerank_max_concurrency: int = 2
    rerank_max_wait_ms: int = 3000
    onnx_threads: int = 2
    final_k: int = 12
    activity_slots: int = 4
    amendment_expansion_k: int = 2
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    reasons: list[str] = field(default_factory=list)


def rrf_fuse(lists: list[list[tuple[int, float]]], rrf_k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, (idx, _) in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    def __init__(
        self,
        chunks_path: Path = Path("data/processed/chunks.jsonl"),
        corpus_path: Path = Path("config/corpus.yaml"),
        pipeline_path: Path = Path("config/pipeline.yaml"),
        index_dir: Path = Path("data/index"),
    ) -> None:
        self.chunks_path, self.corpus_path, self.pipeline_path, self.index_dir = chunks_path, corpus_path, pipeline_path, index_dir
        self._lock = threading.Lock()
        self._chunks: list[Chunk] | None = None
        self._corpus: dict[str, DocMeta] | None = None
        self._cfg: RetrievalSettings | None = None
        self._bm25: BM25Index | None = None
        self._dense: DenseIndex | None = None
        self._reranker: Reranker | None = None
        self._rerank_sem: threading.BoundedSemaphore | None = None
        self._shed_lock = threading.Lock()
        self._rerank_shed_count = 0

    @property
    def rerank_shed_count(self) -> int:
        with self._shed_lock:
            return self._rerank_shed_count

    def _ensure_base(self) -> None:
        if self._chunks is not None:
            return
        with self._lock:
            if self._chunks is not None:
                return
            self._cfg = RetrievalSettings.model_validate(yaml.safe_load(self.pipeline_path.read_text(encoding="utf-8"))["retrieval"])
            self._rerank_sem = threading.BoundedSemaphore(self._cfg.rerank_max_concurrency)
            self._corpus = load_corpus(self.corpus_path)
            self._chunks = [Chunk.model_validate_json(ln) for ln in self.chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self._bm25 = BM25Index([f"{c.section_path}\n{c.text}" for c in self._chunks], k1=self._cfg.bm25_k1, b=self._cfg.bm25_b)

    def _ensure_dense(self) -> DenseIndex:
        self._ensure_base()
        with self._lock:
            if self._dense is None:
                assert self._chunks and self._cfg
                self._dense = DenseIndex(
                    self._chunks,
                    self._cfg.embed_model,
                    self.chunks_path,
                    self.index_dir,
                    threads=self._cfg.onnx_threads,
                )
            return self._dense

    def _ensure_reranker(self) -> Reranker:
        self._ensure_base()
        with self._lock:
            if self._reranker is None:
                assert self._cfg
                self._reranker = Reranker(self._cfg.rerank_model, threads=self._cfg.onnx_threads)
            return self._reranker

    def _expand(self, out: list[ScoredChunk], q0: str, as_of: date, use_bm25: bool, dense: DenseIndex | None) -> None:
        assert self._chunks and self._corpus and self._cfg and self._bm25
        by_id = {r.chunk.chunk_id: r for r in out}
        for doc_id in dict.fromkeys(r.chunk.doc_id for r in list(out)):
            for am_id in amenders_of(doc_id, as_of, self._corpus):
                mask = np.array([c.doc_id == am_id for c in self._chunks], dtype=bool)
                am_lists = ([self._bm25.search(q0, mask, 10)] if use_bm25 else []) + (
                    [dense.search(q0, mask, 10)] if dense else []
                )
                for idx, sc in rrf_fuse(am_lists, self._cfg.rrf_k)[: self._cfg.amendment_expansion_k]:
                    ch, tag = self._chunks[idx], f"amends {doc_id}"
                    if ch.chunk_id in by_id:
                        if tag not in by_id[ch.chunk_id].reasons:
                            by_id[ch.chunk_id].reasons.append(tag)
                    else:
                        item = ScoredChunk(ch, sc, [tag])
                        by_id[ch.chunk_id] = item
                        out.append(item)

    def search(
        self,
        queries: list[str],
        as_of: date,
        final_k: int | None = None,
        use_dense: bool = True,
        use_bm25: bool = True,
        use_rerank: bool = True,
        expand_amendments: bool = True,
        activity_slots: int | None = None,
    ) -> list[ScoredChunk]:
        if not queries:
            return []
        self._ensure_base()
        assert self._chunks and self._corpus and self._cfg and self._bm25
        dense = self._ensure_dense() if use_dense else None
        reranker = self._ensure_reranker() if use_rerank else None
        allowed = np.array([c.doc_id in active_docs(as_of, self._corpus) for c in self._chunks], dtype=bool)
        k = final_k or self._cfg.final_k
        slots = self._cfg.activity_slots if activity_slots is None else activity_slots

        ranked: list[list[tuple[int, float]]] = []
        per_query_fused: list[list[tuple[int, float]]] = []
        reasons: dict[int, set[str]] = {}
        dense_all = dense.search_batch(queries, allowed, self._cfg.per_query_k) if dense is not None else None
        for q_idx, q in enumerate(queries):
            q_lists: list[list[tuple[int, float]]] = []
            if use_bm25:
                bm_hits = self._bm25.search(q, allowed, self._cfg.per_query_k)
                ranked.append(bm_hits)
                q_lists.append(bm_hits)
                for idx, _ in bm_hits:
                    reasons.setdefault(idx, set()).add("bm25")
            if dense_all is not None:
                dn_hits = dense_all[q_idx]
                ranked.append(dn_hits)
                q_lists.append(dn_hits)
                for idx, _ in dn_hits:
                    reasons.setdefault(idx, set()).add("dense")
            per_query_fused.append(rrf_fuse(q_lists, self._cfg.rrf_k))

        fused = rrf_fuse(ranked, self._cfg.rrf_k)
        if not fused:
            return []

        rerank_k = max(0, k - slots) if (len(queries) > 1 and slots > 0) else k
        if rerank_k == 0:
            out: list[ScoredChunk] = []
        elif reranker is not None:
            assert self._rerank_sem is not None
            cand = fused[: self._cfg.rerank_candidates]
            wait_s = max(0.0, self._cfg.rerank_max_wait_ms / 1000.0)
            if self._rerank_sem.acquire(timeout=wait_s):
                try:
                    scores = reranker.rerank(queries[0], [self._chunks[i] for i, _ in cand])
                finally:
                    self._rerank_sem.release()
                top = sorted(zip((i for i, _ in cand), scores), key=lambda x: -x[1])[:rerank_k]
                out = [ScoredChunk(self._chunks[i], s, sorted(reasons[i] | {"rerank"})) for i, s in top]
            else:
                with self._shed_lock:
                    self._rerank_shed_count += 1
                    shed_total = self._rerank_shed_count
                logger.warning("Rerank load-shedding (waited > %dms, total_shed=%d)", self._cfg.rerank_max_wait_ms, shed_total)
                out = [ScoredChunk(self._chunks[i], s, sorted(reasons[i] | {"rerank_shed"})) for i, s in fused[:rerank_k]]
        else:
            out = [ScoredChunk(self._chunks[i], s, sorted(reasons[i])) for i, s in fused[:rerank_k]]

        seen_idx = {r.chunk.chunk_id for r in out}
        if len(queries) > 1 and len(out) < k:
            # First give each analyze query in order its best unseen fused chunk; wrap if space remains.
            cursors = [0] * (len(queries) - 1)
            extra_lists = per_query_fused[1:]
            while len(out) < k:
                progressed = False
                for q_i, q_fused in enumerate(extra_lists):
                    if len(out) >= k:
                        break
                    pos = cursors[q_i]
                    while pos < len(q_fused) and self._chunks[q_fused[pos][0]].chunk_id in seen_idx:
                        pos += 1
                    cursors[q_i] = pos
                    if pos < len(q_fused):
                        idx, sc = q_fused[pos]
                        cursors[q_i] = pos + 1
                        ch = self._chunks[idx]
                        seen_idx.add(ch.chunk_id)
                        out.append(ScoredChunk(ch, sc, sorted(reasons[idx] | {f"activity_q{q_i + 1}"})))
                        progressed = True
                if not progressed:
                    break

        if len(out) < k:
            for idx, sc in fused:
                if len(out) >= k:
                    break
                ch = self._chunks[idx]
                if ch.chunk_id not in seen_idx:
                    seen_idx.add(ch.chunk_id)
                    out.append(ScoredChunk(ch, sc, sorted(reasons[idx])))

        if expand_amendments:
            self._expand(out, queries[0], as_of, use_bm25, dense)
        return out
