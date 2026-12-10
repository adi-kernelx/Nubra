from __future__ import annotations

from fastembed.rerank.cross_encoder import TextCrossEncoder

from planner.ingest.models import Chunk


class Reranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", threads: int | None = None) -> None:
        self.model = TextCrossEncoder(model_name=model_name, threads=threads)

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        if not chunks:
            return []
        docs = [f"{c.section_path}\n{c.text}" for c in chunks]
        return [float(score) for score in self.model.rerank(query, docs)]
