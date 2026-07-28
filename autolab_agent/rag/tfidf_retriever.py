from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from autolab_agent.paper_rag import expand_query

from .schemas import DocumentChunk, RetrievedChunk, load_chunks_jsonl


class TfidfRetriever:
    def __init__(
        self,
        chunks: list[DocumentChunk],
        vectorizer: Any | None = None,
        matrix: Any | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("chunks must not be empty")
        self.chunks = chunks
        self.vectorizer = vectorizer or TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), max_features=80000, sublinear_tf=True
        )
        self.matrix = matrix if matrix is not None else self.vectorizer.fit_transform(
            [chunk.text for chunk in chunks]
        )
        if self.matrix.shape[0] != len(chunks):
            raise ValueError("TF-IDF matrix row count does not match chunk count")

    @classmethod
    def from_chunks_path(cls, path: Path) -> "TfidfRetriever":
        return cls(load_chunks_jsonl(path))

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        vector = self.vectorizer.transform([expand_query(query)])
        scores = (self.matrix @ vector.T).toarray().ravel()
        indices = scores.argsort()[::-1][: min(top_k, len(self.chunks))]
        return [
            RetrievedChunk(
                chunk=self.chunks[int(index)],
                score=float(scores[int(index)]),
                rank=rank,
                retriever="tfidf",
            )
            for rank, index in enumerate(indices, start=1)
        ]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, directory / "tfidf_vectorizer.joblib")
        sparse.save_npz(directory / "tfidf_matrix.npz", self.matrix)
        (directory / "manifest.json").write_text(
            json.dumps({"chunk_count": len(self.chunks), "dimension": self.matrix.shape[1]}, indent=2)
            + "\n",
            encoding="utf-8",
        )
