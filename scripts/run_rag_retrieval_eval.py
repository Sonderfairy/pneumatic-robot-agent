from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from autolab_agent.io_utils import write_markdown
from autolab_agent.paper_rag import retrieve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate local paper RAG retrieval.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/rag_eval_questions.example.jsonl"),
        help="JSONL file with fixed retrieval evaluation questions.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("data/rag_index"),
        help="Directory containing the local TF-IDF index.",
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/rag_retrieval_eval_report.md"),
    )
    return parser.parse_args()


def load_questions(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation questions file not found: {path}")

    questions: list[dict] = []
    with path.open("r", encoding="utf-8-sig") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            for field in ["id", "category", "question", "expected_keywords"]:
                if field not in item:
                    raise ValueError(f"Missing field {field} at {path}:{line_number}")
            questions.append(item)
    return questions


def evaluate_question(item: dict, index_dir: Path, top_k: int) -> dict:
    results = retrieve(item["question"], index_dir, top_k=top_k)
    combined_text = normalize_for_keyword_match(
        "\n".join(str(result["text"]) for result in results)
    )
    expected_keywords = list(item["expected_keywords"])
    matched_keywords = [
        keyword
        for keyword in expected_keywords
        if normalize_for_keyword_match(keyword) in combined_text
    ]
    missing_keywords = [
        keyword
        for keyword in expected_keywords
        if normalize_for_keyword_match(keyword) not in combined_text
    ]

    return {
        "id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "top_pages": [result["page"] for result in results],
        "top_chunk_ids": [result["chunk_id"] for result in results],
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "retrieval_pass": not missing_keywords,
    }


def normalize_for_keyword_match(text: str) -> str:
    return "".join(str(text).lower().split())


def build_report(evaluations: list[dict], top_k: int) -> str:
    passed = sum(1 for evaluation in evaluations if evaluation["retrieval_pass"])
    total = len(evaluations)
    pass_rate = passed / total * 100 if total else 0.0

    lines = [
        "# RAG Retrieval Evaluation Report",
        "",
        "## Summary",
        "",
        f"- Total questions: {total}",
        f"- Passed: {passed}",
        f"- Pass rate: {pass_rate:.1f}%",
        f"- Top-k: {top_k}",
        "",
        "## Results",
        "",
        (
            "| ID | Category | Question | Retrieval Pass | Matched Keywords | "
            "Missing Keywords | Top Pages | Top Chunk IDs |"
        ),
        "|---|---|---|---:|---|---|---|---|",
    ]
    for evaluation in evaluations:
        lines.append(
            "| {id} | {category} | {question} | {passed} | {matched} | {missing} | {pages} | {chunks} |".format(
                id=evaluation["id"],
                category=evaluation["category"],
                question=evaluation["question"],
                passed=str(evaluation["retrieval_pass"]).lower(),
                matched=", ".join(evaluation["matched_keywords"]) or "-",
                missing=", ".join(evaluation["missing_keywords"]) or "-",
                pages=", ".join(str(page) for page in evaluation["top_pages"]),
                chunks=", ".join(evaluation["top_chunk_ids"]),
            )
        )

    lines.extend(["", "## Questions", ""])
    for evaluation in evaluations:
        lines.extend(
            [
                f"### {evaluation['id']} - {evaluation['category']}",
                "",
                evaluation["question"],
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    questions = load_questions(args.questions)

    try:
        evaluations = [
            evaluate_question(item, args.index_dir, top_k=args.top_k)
            for item in questions
        ]
    except FileNotFoundError as exc:
        print(exc)
        print("Please run: python scripts/build_paper_index.py")
        raise SystemExit(1) from exc

    passed = sum(1 for evaluation in evaluations if evaluation["retrieval_pass"])
    total = len(evaluations)
    pass_rate = passed / total * 100 if total else 0.0

    write_markdown(args.report, build_report(evaluations, top_k=args.top_k))

    print("RAG retrieval evaluation completed.")
    print(f"Passed: {passed}/{total}")
    print(f"Pass rate: {pass_rate:.1f}%")
    print(f"Report saved to {args.report}")


if __name__ == "__main__":
    main()
