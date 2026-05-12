from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from autolab_agent.research_graph import build_research_graph


DEFAULT_QUESTION = (
    "结合论文内容和批量实验结果，分析 CHADRC 是否比 ADRC 更适合当前"
    "气动平移机器人平台，并给出下一步实验建议。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LangGraph Research Agent.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        default=False,
        help="Use local fallback report without calling LLM.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/research_graph_report.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    initial_state = {
        "question": args.question,
        "top_k": args.top_k,
        "max_context_chars": args.max_context_chars,
        "no_llm": args.no_llm,
        "errors": [],
        "output_path": args.output,
    }

    graph = build_research_graph()
    result = graph.invoke(initial_state)

    print(f"Question type: {result.get('question_type', '')}")
    print(f"Evidence quality: {result.get('evidence_quality', '')}")
    print(f"Output saved to: {result.get('output_path', args.output)}")

    errors = result.get("errors", [])
    if errors:
        print("Errors:")
        for error in errors:
            print(f"- {error}")
    else:
        print("Errors: none")


if __name__ == "__main__":
    main()
