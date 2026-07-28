from __future__ import annotations

from .retriever_base import Retriever
from .schemas import RetrievedChunk


class HybridRetriever:
    """Fuse rankings with reciprocal-rank fusion; scores are not mixed directly."""

    def __init__(self, lexical: Retriever, vector: Retriever, rrf_k: int = 60) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.lexical = lexical
        self.vector = vector
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        candidates: dict[str, RetrievedChunk] = {}
        scores: dict[str, float] = {}
        for result in self.lexical.search(query, top_k) + self.vector.search(query, top_k):
            chunk_id = result.chunk.chunk_id
            candidates.setdefault(chunk_id, result)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + result.rank)
        ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:top_k]
        return [
            RetrievedChunk(candidates[chunk_id].chunk, scores[chunk_id], rank, "hybrid")
            for rank, chunk_id in enumerate(ordered, start=1)
        ]
