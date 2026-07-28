from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    source: str
    page: int | None
    section: str | None = None
    document_id: str = ""
    char_start: int | None = None
    char_end: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("chunk_id must not be empty")
        if not self.text.strip():
            raise ValueError("text must not be empty")
        if not self.source.strip():
            raise ValueError("source must not be empty")
        if self.page is not None and self.page <= 0:
            raise ValueError("page must be a positive integer or null")
        if self.char_start is not None and self.char_start < 0:
            raise ValueError("char_start must be non-negative or null")
        if self.char_end is not None and self.char_end < 0:
            raise ValueError("char_end must be non-negative or null")
        if (
            self.char_start is not None
            and self.char_end is not None
            and self.char_end < self.char_start
        ):
            raise ValueError("char_end must not be smaller than char_start")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentChunk":
        payload = dict(data)
        payload.setdefault("section", None)
        payload.setdefault("document_id", "")
        payload.setdefault("char_start", None)
        payload.setdefault("char_end", None)
        payload.setdefault("metadata", {})
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: DocumentChunk
    score: float
    rank: int
    retriever: str

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError("rank must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.chunk.to_dict(),
            "score": float(self.score),
            "rank": self.rank,
            "retriever": self.retriever,
        }


def load_chunks_jsonl(path: Path) -> list[DocumentChunk]:
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")
    chunks: list[DocumentChunk] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise TypeError("chunk must be a JSON object")
                chunks.append(DocumentChunk.from_dict(raw))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid chunk at {path}:{line_number}: {exc}") from exc
    return chunks


def save_chunks_jsonl(chunks: list[DocumentChunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
