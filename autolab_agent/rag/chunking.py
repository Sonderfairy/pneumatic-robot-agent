from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TextSpan:
    text: str
    start: int
    end: int
    section: str | None = None


def clean_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t\f\v]+", " ", normalized)
    normalized = "\n".join(line.strip() for line in normalized.splitlines())
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def stable_document_id(source: str) -> str:
    normalized = source.replace("\\", "/").lower().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:16]


def stable_chunk_id(document_id: str, page: int | None, start: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    page_part = f"p{page}" if page is not None else "pnull"
    return f"{document_id}_{page_part}_{start}_{digest}"


def _section_at(text: str, start: int) -> str | None:
    heading: str | None = None
    consumed = 0
    for line in text.splitlines(keepends=True):
        if consumed > start:
            break
        match = re.match(r"^#{1,6}\s+(.+?)\s*$", line.strip())
        if match:
            heading = match.group(1)
        consumed += len(line)
    return heading


def split_text_spans(
    text: str,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    min_chars: int = 20,
    detect_sections: bool = False,
) -> list[TextSpan]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
    normalized = clean_text(text)
    if not normalized:
        return []
    spans: list[TextSpan] = []
    seen: set[str] = set()
    step = chunk_size - chunk_overlap
    for start in range(0, len(normalized), step):
        raw = normalized[start : start + chunk_size]
        stripped = raw.strip()
        if len(stripped) >= min_chars and stripped not in seen:
            leading = len(raw) - len(raw.lstrip())
            actual_start = start + leading
            spans.append(
                TextSpan(
                    text=stripped,
                    start=actual_start,
                    end=actual_start + len(stripped),
                    section=_section_at(normalized, actual_start) if detect_sections else None,
                )
            )
            seen.add(stripped)
        if start + chunk_size >= len(normalized):
            break
    return spans
