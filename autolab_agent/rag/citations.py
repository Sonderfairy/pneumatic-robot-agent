from __future__ import annotations

import re

from .schemas import RetrievedChunk


CITATION_RE = re.compile(r"\[(\d+)\]")


def citation_lines(results: list[RetrievedChunk]) -> list[str]:
    lines: list[str] = []
    for number, result in enumerate(results, start=1):
        page = "null" if result.chunk.page is None else str(result.chunk.page)
        lines.append(
            f"[{number}] source={result.chunk.source}, page={page}, "
            f"chunk_id={result.chunk.chunk_id}"
        )
    return lines


def validate_answer_citations(
    answer: str, results: list[RetrievedChunk]
) -> tuple[bool, list[str]]:
    numbers = [int(value) for value in CITATION_RE.findall(answer)]
    errors: list[str] = []
    if not numbers:
        errors.append("Answer contains no citation markers")
    invalid = sorted({number for number in numbers if number < 1 or number > len(results)})
    if invalid:
        errors.append("Answer references unavailable citations: " + ", ".join(map(str, invalid)))
    return not errors, errors


def format_answer_with_citations(answer: str, results: list[RetrievedChunk]) -> str:
    lines = citation_lines(results)
    return "\n".join(
        [
            "回答",
            answer.strip(),
            "",
            "依据",
            *(lines or ["当前知识库中没有足够依据。"]),
            "",
            "限制与说明",
            "回答仅基于以上实际检索片段；本系统不执行真实硬件控制。",
        ]
    )
