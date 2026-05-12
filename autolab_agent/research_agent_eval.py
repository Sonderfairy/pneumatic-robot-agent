from __future__ import annotations

import json
import re
from pathlib import Path


def load_eval_cases(path: Path) -> list[dict]:
    """Load Research Agent behavior eval cases from a JSONL file."""

    cases: list[dict] = []
    with path.open("r", encoding="utf-8-sig") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                cases.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return cases


def normalize_text(text: str) -> str:
    """Normalize text for case-insensitive keyword matching while preserving Chinese."""

    lowered = str(text).lower()
    return re.sub(r"\s+", " ", lowered).strip()


def keyword_match_score(
    text: str,
    keywords: list[str],
) -> tuple[list[str], list[str]]:
    """Return matched and missing keywords using case-insensitive substring matching."""

    if not keywords:
        return [], []

    normalized_text = normalize_text(text)
    matched_keywords: list[str] = []
    missing_keywords: list[str] = []
    for keyword in keywords:
        if normalize_text(keyword) in normalized_text:
            matched_keywords.append(keyword)
        else:
            missing_keywords.append(keyword)
    return matched_keywords, missing_keywords


def forbidden_focus_hits(text: str, forbidden_phrases: list[str]) -> list[str]:
    """Return forbidden phrases that appear in the agent output."""

    if not forbidden_phrases:
        return []

    normalized_text = normalize_text(text)
    return [
        phrase
        for phrase in forbidden_phrases
        if normalize_text(phrase) in normalized_text
    ]


def evaluate_agent_output(
    case: dict,
    output: str,
    detected_question_type: str | None = None,
) -> dict:
    """Evaluate one Research Agent output against one behavior eval case."""

    expected_question_type = case.get("expected_question_type", "")
    resolved_detected_type = (
        detected_question_type
        if detected_question_type is not None
        else case.get("detected_question_type", "unknown")
    )
    question_type_pass = resolved_detected_type == expected_question_type

    must_include = list(case.get("must_include", []))
    matched_keywords, missing_keywords = keyword_match_score(output, must_include)
    forbidden_hits = forbidden_focus_hits(output, list(case.get("must_not_focus", [])))
    expected_sections = list(case.get("expected_sections", []))
    expected_sections_found, expected_sections_missing = keyword_match_score(
        output,
        expected_sections,
    )

    max_missing_keywords = len(must_include) / 2
    max_missing_sections = len(expected_sections) / 2
    keyword_pass = len(missing_keywords) <= max_missing_keywords
    section_pass = len(expected_sections_missing) <= max_missing_sections
    forbidden_pass = not forbidden_hits

    notes: list[str] = []
    if not question_type_pass:
        notes.append(
            f"question type mismatch: expected {expected_question_type}, got {resolved_detected_type}"
        )
    if not keyword_pass:
        notes.append("too many required keywords are missing")
    if not forbidden_pass:
        notes.append("forbidden focus phrase detected")
    if not section_pass:
        notes.append("too many expected sections are missing")

    passed = question_type_pass and keyword_pass and forbidden_pass and section_pass
    if passed:
        notes.append("passed")

    return {
        "id": case.get("id", ""),
        "category": case.get("category", ""),
        "question": case.get("question", ""),
        "expected_question_type": expected_question_type,
        "detected_question_type": resolved_detected_type,
        "question_type_pass": question_type_pass,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "forbidden_hits": forbidden_hits,
        "expected_sections_found": expected_sections_found,
        "expected_sections_missing": expected_sections_missing,
        "pass": passed,
        "notes": "; ".join(notes),
    }


def render_eval_report(results: list[dict]) -> str:
    """Render Research Agent behavior eval results as Markdown."""

    total = len(results)
    passed = sum(1 for result in results if result.get("pass"))
    failed = total - passed
    pass_rate = passed / total * 100 if total else 0.0

    lines = [
        "# Research Agent Eval Report",
        "",
        "## Summary",
        "",
        f"- Total cases: {total}",
        f"- Passed: {passed}",
        f"- Failed: {failed}",
        f"- Pass rate: {pass_rate:.1f}%",
        "",
        "## Details",
        "",
    ]

    for result in results:
        lines.extend(
            [
                f"### {result.get('id', '')}",
                "",
                f"- Question: {result.get('question', '')}",
                f"- Expected type: {result.get('expected_question_type', '')}",
                f"- Detected type: {result.get('detected_question_type', '')}",
                f"- Pass: {str(result.get('pass', False)).lower()}",
                f"- Matched keywords: {format_list(result.get('matched_keywords', []))}",
                f"- Missing keywords: {format_list(result.get('missing_keywords', []))}",
                f"- Forbidden hits: {format_list(result.get('forbidden_hits', []))}",
                (
                    "- Expected sections found: "
                    f"{format_list(result.get('expected_sections_found', []))}"
                ),
                (
                    "- Expected sections missing: "
                    f"{format_list(result.get('expected_sections_missing', []))}"
                ),
                f"- Notes: {result.get('notes', '')}",
                "",
            ]
        )

    return "\n".join(lines)


def format_list(values: list[str]) -> str:
    return ", ".join(values) if values else "-"
