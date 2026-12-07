from __future__ import annotations

import hashlib
from pathlib import Path
import time

from fastembed import TextEmbedding
import numpy as np

from planner.ingest.models import Chunk


def _chunks_hash(chunks_path: Path, model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(chunks_path.read_bytes())
    return h.hexdigest()


class DenseIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = "BAAI/bge-small-en-v1.5",
        chunks_path: Path = Path("data/processed/chunks.jsonl"),
        index_dir: Path = Path("data/index"),
    ) -> None:
        self.model = TextEmbedding(model_name=model_name)
        self.index_dir = index_dir
        self.emb_path = index_dir / "embeddings.npy"
        self.hash_path = index_dir / "chunks.sha256"
        self.build_time_s = 0.0
        self.embeddings = self._load_or_build(chunks, model_name, chunks_path)

    def _load_or_build(
        self,
        chunks: list[Chunk],
        model_name: str,
        chunks_path: Path,
    ) -> np.ndarray:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        expected_hash = _chunks_hash(chunks_path, model_name)
        if self.emb_path.exists() and self.hash_path.exists():
            if self.hash_path.read_text(encoding="utf-8").strip() == expected_hash:
                arr = np.load(self.emb_path)
                if len(arr) == len(chunks):
                    return arr.astype(np.float32, copy=False)

        t0 = time.perf_counter()
        passages = [f"passage: {c.section_path}\n{c.text}" for c in chunks]
        vecs = np.asarray(list(self.model.embed(passages, batch_size=64)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        vecs = vecs / norms
        np.save(self.emb_path, vecs)
        self.hash_path.write_text(expected_hash + "\n", encoding="utf-8")
        self.build_time_s = time.perf_counter() - t0
        return vecs

    def search(
        self,
        query: str,
        allowed_mask: np.ndarray | None = None,
        top_k: int = 30,
    ) -> list[tuple[int, float]]:
        if len(self.embeddings) == 0:
            return []
        q_vec = np.asarray(next(iter(self.model.embed([f"query: {query}"]))), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            q_vec = q_vec / q_norm
        scores = self.embeddings @ q_vec

        if allowed_mask is not None:
            valid = np.flatnonzero(allowed_mask)
        else:
            valid = np.arange(len(scores))
        if len(valid) == 0:
            return []

        top_local = np.argsort(-scores[valid], kind="mergesort")[:top_k]
        return [(int(valid[j]), float(scores[valid[j]])) for j in top_local]
