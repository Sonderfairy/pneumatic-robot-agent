from __future__ import annotations

from typing import Protocol

from .schemas import RetrievedChunk


class Retriever(Protocol):
    def search(self, query: str, top_k: int) -> list[RetrievedChunk]: ...
