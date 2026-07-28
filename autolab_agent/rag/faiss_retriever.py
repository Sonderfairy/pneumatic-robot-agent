from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .schemas import DocumentChunk, RetrievedChunk, load_chunks_jsonl


class Encoder(Protocol):
    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...


def load_encoder(model_path: str, model_name: str) -> Encoder:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "FAISS retrieval requires sentence-transformers; install requirements-rag.txt"
        ) from exc
    selected = model_path or model_name
    if not selected:
        raise ValueError("An embedding model path or name is required")
    local_only = bool(model_path)
    try:
        return SentenceTransformer(selected, local_files_only=local_only)
    except TypeError:
        return SentenceTransformer(selected)


def _faiss_module() -> Any:
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("FAISS retrieval requires faiss-cpu") from exc
    return faiss


def _normalized_embeddings(encoder: Encoder, texts: list[str]) -> np.ndarray:
    values = encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != len(texts) or array.shape[1] <= 0:
        raise ValueError("Embedding encoder returned an invalid matrix")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embedding encoder returned a zero vector")
    return np.ascontiguousarray(array / norms)


class FaissRetriever:
    def __init__(self, chunks: list[DocumentChunk], index: Any, encoder: Encoder) -> None:
        if not chunks:
            raise ValueError("chunks must not be empty")
        if int(index.ntotal) != len(chunks):
            raise ValueError("FAISS index row count does not match metadata chunk count")
        self.chunks = chunks
        self.index = index
        self.encoder = encoder

    @classmethod
    def build(cls, chunks: list[DocumentChunk], encoder: Encoder) -> "FaissRetriever":
        if not chunks:
            raise ValueError("chunks must not be empty")
        faiss = _faiss_module()
        vectors = _normalized_embeddings(encoder, [chunk.text for chunk in chunks])
        index = faiss.IndexFlatIP(int(vectors.shape[1]))
        index.add(vectors)
        return cls(chunks, index, encoder)

    @classmethod
    def load(
        cls,
        index_path: Path,
        metadata_path: Path,
        encoder: Encoder,
    ) -> "FaissRetriever":
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"FAISS metadata not found: {metadata_path}")
        faiss = _faiss_module()
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid FAISS metadata JSON: {metadata_path}") from exc
        if not isinstance(metadata, dict) or not isinstance(metadata.get("chunks"), list):
            raise ValueError("FAISS metadata must contain a chunks list")
        chunks = [DocumentChunk.from_dict(item) for item in metadata["chunks"]]
        index = faiss.read_index(str(index_path))
        expected_count = metadata.get("chunk_count")
        expected_dim = metadata.get("dimension")
        if expected_count != len(chunks) or int(index.ntotal) != len(chunks):
            raise ValueError("FAISS index/metadata count mismatch")
        if expected_dim != int(index.d):
            raise ValueError("FAISS index/metadata embedding dimension mismatch")
        return cls(chunks, index, encoder)

    def save(self, index_path: Path, metadata_path: Path, model: str) -> None:
        faiss = _faiss_module()
        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        metadata = {
            "schema_version": 1,
            "chunk_count": len(self.chunks),
            "dimension": int(self.index.d),
            "metric": "inner_product_on_l2_normalized_vectors",
            "embedding_model": model,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        vector = _normalized_embeddings(self.encoder, [query])
        scores, indices = self.index.search(vector, min(top_k, len(self.chunks)))
        results: list[RetrievedChunk] = []
        for rank, (score, index) in enumerate(zip(scores[0], indices[0]), start=1):
            if index < 0 or index >= len(self.chunks):
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(index)],
                    score=float(score),
                    rank=rank,
                    retriever="faiss",
                )
            )
        return results


def build_faiss_from_chunks(
    chunks_path: Path,
    index_path: Path,
    metadata_path: Path,
    *,
    model_path: str = "",
    model_name: str = "BAAI/bge-small-zh-v1.5",
) -> FaissRetriever:
    chunks = load_chunks_jsonl(chunks_path)
    encoder = load_encoder(model_path, model_name)
    retriever = FaissRetriever.build(chunks, encoder)
    retriever.save(index_path, metadata_path, model_path or model_name)
    return retriever
