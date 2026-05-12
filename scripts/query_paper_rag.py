from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from autolab_agent.io_utils import write_markdown
from autolab_agent.paper_rag import format_retrieval_results, retrieve
from autolab_agent.rag_answerer import (
    answer_with_llm,
    load_cached_answer,
    make_cache_key,
    save_cached_answer,
)


RETRIEVAL_CHECK = """Retrieval Check:
- If the top results do not contain enough information to answer the question, try:
  1. using more specific keywords
  2. increasing --top-k
  3. adding a manual note file into data/papers/
  4. checking whether PDF text extraction is complete
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query the local paper RAG index.")
    parser.add_argument(
        "query",
        nargs="?",
        default="气动平移机器人实验平台由哪些硬件组成？",
        help="Search query.",
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--max-context-chars", type=int, default=8000)
    parser.add_argument("--no-llm", action="store_true", help="Retrieve chunks only.")
    parser.add_argument("--no-cache", action="store_true", help="Disable cached LLM answers.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/rag_cache"),
        help="Directory for cached LLM answers.",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Save answer output to reports/paper_rag_answer_report.md.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("data/rag_index"),
        help="Directory containing the local TF-IDF index.",
    )
    return parser.parse_args()


def build_retrieval_output(query: str, top_k: int, results: list[dict], max_chars: int) -> str:
    return "\n".join(
        [
            f"Query: {query}",
            "",
            f"Top-{top_k} results:",
            "",
            format_retrieval_results(results, max_chars=max_chars),
            "",
            RETRIEVAL_CHECK,
        ]
    )


def build_llm() -> ChatOpenAI | None:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("MODEL_NAME")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key or not model_name:
        return None
    return ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url)


def get_model_name() -> str | None:
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv("MODEL_NAME")


def build_answer_report(question: str, answer: str, results: list[dict]) -> str:
    metadata_lines = [
        (
            f"- rank: {result['rank']}, source: {result['source']}, "
            f"page: {result['page']}, score: {float(result['score']):.4f}, "
            f"chunk_id: {result['chunk_id']}"
        )
        for result in results
    ]
    return "\n".join(
        [
            "# Paper RAG Answer Report",
            "",
            "## Question",
            "",
            question,
            "",
            "## Answer",
            "",
            answer,
            "",
            "## Retrieval Metadata",
            "",
            *metadata_lines,
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    try:
        results = retrieve(args.query, args.index_dir, top_k=args.top_k)
    except FileNotFoundError as exc:
        print(exc)
        print("Please run: python scripts/build_paper_index.py")
        return

    if args.no_llm:
        output = build_retrieval_output(args.query, args.top_k, results, args.max_chars)
        print(output)
        return

    llm = build_llm()
    if llm is None:
        print("Missing API config. Use --no-llm to retrieve chunks only.")
        return

    model_name = get_model_name()
    if model_name is None:
        print("Missing API config. Use --no-llm to retrieve chunks only.")
        return

    cache_key = make_cache_key(args.query, results, model_name)
    cache_path = args.cache_dir / f"{cache_key}.md"
    if not args.no_cache:
        cached_answer = load_cached_answer(args.cache_dir, cache_key)
        if cached_answer is not None:
            print(cached_answer)
            print(f"Loaded answer from cache: {cache_path}")
            return

    try:
        answer = answer_with_llm(
            args.query,
            results,
            llm,
            max_total_chars=args.max_context_chars,
        )
    except Exception as exc:
        message = f"{exc.__class__.__name__}: {exc}"
        lowered = message.lower()
        if any(
            marker in lowered
            for marker in ["ratelimiterror", "429", "resource_exhausted", "quota"]
        ):
            print("Gemini quota exhausted. Falling back to local retrieval results.")
            print("Suggested actions:")
            print("1. Use --no-llm")
            print("2. Try again tomorrow")
            print("3. Switch MODEL_NAME to gemini-2.5-flash-lite")
            print("4. Reduce top-k / max-context-chars")
        else:
            print(f"LLM call failed: {message}")
            print("Falling back to local retrieval results.")
        print()
        print(build_retrieval_output(args.query, args.top_k, results, args.max_chars))
        return

    print(answer)
    if not args.no_cache:
        save_cached_answer(args.cache_dir, cache_key, answer)

    if args.save_report:
        report_path = Path("reports/paper_rag_answer_report.md")
        write_markdown(report_path, build_answer_report(args.query, answer, results))
        print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
