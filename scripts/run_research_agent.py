from __future__ import annotations

import argparse
import os
import subprocess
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
from autolab_agent.research_agent import (
    answer_research_question,
    build_research_context,
    build_research_prompt,
    load_algorithm_comparison,
    load_batch_summary,
    load_safety_report,
)


DEFAULT_QUESTION = (
    "结合论文内容和批量实验结果，分析 CHADRC 是否比 ADRC 更适合当前"
    "气动平移机器人平台，并给出下一步实验建议。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a deterministic research assistant workflow."
    )
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument("--no-llm", action="store_true", help="Build local summary only.")
    parser.add_argument(
        "--save-report",
        dest="save_report",
        action="store_true",
        default=True,
        help="Save reports/research_agent_report.md. Enabled by default.",
    )
    parser.add_argument(
        "--no-save-report",
        dest="save_report",
        action="store_false",
        help="Do not save reports/research_agent_report.md.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("data/rag_index"),
        help="Directory containing the local paper RAG index.",
    )
    return parser.parse_args()


def run_project_script(script_name: str) -> None:
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script_name)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def ensure_batch_reports() -> None:
    summary_path = PROJECT_ROOT / "reports" / "batch_summary.csv"
    comparison_path = PROJECT_ROOT / "reports" / "algorithm_comparison.md"
    if summary_path.exists() and comparison_path.exists():
        return

    log_dir = PROJECT_ROOT / "data" / "experiment_logs"
    if not log_dir.exists() or not any(log_dir.glob("*.csv")):
        print("Batch logs not found. Generating sample batch logs...")
        run_project_script("make_batch_sample_logs.py")

    print("Batch summary not found. Running batch analyzer...")
    run_project_script("batch_analyze_logs.py")


def ensure_safety_report() -> None:
    safety_path = PROJECT_ROOT / "reports" / "safety_check_report.md"
    if safety_path.exists():
        return
    print("Safety report not found. Running Safety Checker...")
    run_project_script("check_experiment_config.py")


def build_llm() -> ChatOpenAI | None:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("MODEL_NAME")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key or not model_name:
        return None
    return ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url)


def build_local_materials_report(
    question: str,
    rag_results: list[dict],
    batch_summary: str,
    algorithm_comparison: str,
    safety_report: str,
    max_context_chars: int,
) -> str:
    context = build_research_context(
        question=question,
        rag_results=rag_results,
        batch_summary=batch_summary,
        algorithm_comparison=algorithm_comparison,
        safety_report=safety_report,
        max_chars=max_context_chars,
    )
    return "\n".join(
        [
            "# Research Assistant Local Materials",
            "",
            "LLM was not used for this report. This file contains the local evidence package for review.",
            "",
            "## Retrieval Preview",
            "",
            format_retrieval_results(rag_results, max_chars=700),
            "",
            "## Research Context",
            "",
            context,
            "",
        ]
    )


def save_report_if_enabled(content: str, enabled: bool) -> None:
    if not enabled:
        return
    report_path = PROJECT_ROOT / "reports" / "research_agent_report.md"
    write_markdown(report_path, content)
    print(f"Report saved to {report_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    args = parse_args()

    try:
        rag_results = retrieve(args.question, PROJECT_ROOT / args.index_dir, top_k=args.top_k)
    except FileNotFoundError as exc:
        print(exc)
        print("Please run: python scripts/build_paper_index.py")
        raise SystemExit(1) from exc

    ensure_batch_reports()
    ensure_safety_report()

    batch_summary = load_batch_summary(PROJECT_ROOT / "reports" / "batch_summary.csv")
    algorithm_comparison = load_algorithm_comparison(
        PROJECT_ROOT / "reports" / "algorithm_comparison.md"
    )
    safety_report = load_safety_report(PROJECT_ROOT / "reports" / "safety_check_report.md")

    local_report = build_local_materials_report(
        args.question,
        rag_results,
        batch_summary,
        algorithm_comparison,
        safety_report,
        args.max_context_chars,
    )

    if args.no_llm:
        print(local_report)
        save_report_if_enabled(local_report, args.save_report)
        return

    llm = build_llm()
    if llm is None:
        print("Missing API config. Falling back to local materials summary.")
        print("Use --no-llm to avoid LLM mode explicitly.")
        print()
        print(local_report)
        save_report_if_enabled(local_report, args.save_report)
        return

    try:
        answer = answer_research_question(
            question=args.question,
            rag_results=rag_results,
            llm=llm,
            batch_summary=batch_summary,
            algorithm_comparison=algorithm_comparison,
            safety_report=safety_report,
            max_chars=args.max_context_chars,
        )
    except Exception as exc:
        message = f"{exc.__class__.__name__}: {exc}"
        lowered = message.lower()
        if any(
            marker in lowered
            for marker in ["ratelimiterror", "429", "resource_exhausted", "quota"]
        ):
            print("Gemini quota exhausted. Falling back to local materials summary.")
        else:
            print(f"LLM call failed: {message}")
            print("Falling back to local materials summary.")
        print("Try again later, reduce --top-k / --max-context-chars, or use --no-llm.")
        print()
        print(local_report)
        save_report_if_enabled(local_report, args.save_report)
        return

    print(answer)
    save_report_if_enabled(answer, args.save_report)


if __name__ == "__main__":
    main()
