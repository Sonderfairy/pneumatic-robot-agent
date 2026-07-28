from __future__ import annotations

from .schemas import RetrievedChunk


def validate_evidence(
    results: list[RetrievedChunk],
    *,
    minimum_score: float = 0.0,
) -> tuple[list[RetrievedChunk], list[str]]:
    valid: list[RetrievedChunk] = []
    errors: list[str] = []
    seen: set[str] = set()
    for result in results:
        chunk = result.chunk
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        if not chunk.text.strip() or not chunk.source.strip():
            errors.append(f"Invalid evidence metadata for chunk {chunk.chunk_id}")
            continue
        if result.score < minimum_score:
            continue
        valid.append(result)
    return valid, errors


def evidence_context(results: list[RetrievedChunk], max_chars: int = 8000) -> str:
    blocks: list[str] = []
    used = 0
    for number, result in enumerate(results, start=1):
        page = "null" if result.chunk.page is None else str(result.chunk.page)
        block = (
            f"[{number}] source={result.chunk.source}, page={page}, "
            f"chunk_id={result.chunk.chunk_id}\n{result.chunk.text}"
        )
        remaining = max_chars - used
        if remaining <= 0:
            break
        blocks.append(block[:remaining])
        used += len(block[:remaining])
    return "\n\n".join(blocks)
