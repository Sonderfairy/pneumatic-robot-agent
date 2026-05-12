from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from autolab_agent.io_utils import write_markdown
from autolab_agent.research_agent_eval import (
    evaluate_agent_output,
    load_eval_cases,
    render_eval_report,
)

try:
    from autolab_agent import research_agent
except ImportError:  # pragma: no cover - defensive fallback
    research_agent = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Research Agent behavior evaluation."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("data/research_agent_eval_questions.example.jsonl"),
        help="JSONL file with Research Agent behavior eval cases.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/research_agent_eval_report.md"),
        help="Markdown eval report output path.",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Call the real Research Agent. Default mode does not call LLM.",
    )
    parser.add_argument(
        "--backend",
        choices=["research_agent", "research_graph"],
        default="research_agent",
        help="Backend to evaluate. Defaults to the original Research Agent behavior checks.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional limit on number of eval cases.",
    )
    return parser.parse_args()


def classify_question(question: str) -> str:
    classifier = getattr(research_agent, "classify_research_question", None)
    if callable(classifier):
        return classifier(question)
    return fallback_classify_research_question(question)


def fallback_classify_research_question(question: str) -> str:
    lowered = question.lower()
    if "总结当前系统下一步" in lowered or (
        "论文" in lowered and "实验数据" in lowered and "安全检查" in lowered
    ):
        return "general_research"
    if any(
        keyword in lowered
        for keyword in ["算法原理", "基本原理", "基本思想", "原理和区别", "控制原理", "算法机制"]
    ):
        return "algorithm_principle"
    if ("chadrc" in lowered and "adrc" in lowered) and any(
        keyword in lowered for keyword in ["优势", "区别", "相比", "对比", "更适合", "更好"]
    ):
        return "algorithm_comparison"
    rules = [
        (
            "safety_analysis",
            [
                "safety checker",
                "安全",
                "气源压力",
                "比例阀电压",
                "人工确认",
                "真实硬件",
                "真实机器人硬件",
                "不能直接控制",
                "不能让 llm",
                "llm",
                "安全约束",
            ],
        ),
        (
            "experiment_platform",
            [
                "实验平台",
                "平台组成",
                "硬件组成",
                "包括哪几个部分",
                "具体包括",
                "控制系统平台",
                "气动机器人平台",
                "比例阀",
                "位移传感器",
                "空气压缩机",
                "控制器",
                "crio",
                "labview",
                "气缸",
            ],
        ),
        (
            "experiment_procedure",
            [
                "实验步骤",
                "操作步骤",
                "完整流程",
                "怎么做实验",
                "实验流程",
                "实验操作",
                "详细步骤",
                "完整步骤",
                "实验准备",
                "操作流程",
                "如何开展实验",
                "怎么运行实验",
            ],
        ),
        (
            "algorithm_overview",
            ["用到了哪些算法", "使用了哪些算法", "算法列表", "控制算法有哪些", "实验过程中用到了哪些算法"],
        ),
        (
            "algorithm_principle",
            [
                "算法原理",
                "基本原理",
                "基本思想",
                "原理和区别",
                "adrc 原理",
                "chadrc 原理",
                "不同算法区别",
                "控制原理",
                "详细介绍算法",
                "算法机制",
            ],
        ),
        (
            "control_effect_analysis",
            ["控制效果", "不同算法效果", "控制性能", "算法表现", "控制效果怎么样", "运行效果", "跟踪效果"],
        ),
        (
            "evaluation_method",
            ["如何观测", "如何评估", "运行结果", "观测结果", "评估方法", "评价指标", "如何分析结果", "怎么评估控制算法"],
        ),
        (
            "result_quality_judgement",
            ["结果好坏", "如何评价实验结果", "实验结果是否好", "判断标准", "结果优劣", "好坏判断"],
        ),
        (
            "paper_core_problem",
            ["核心问题", "难点", "解决了什么问题", "研究难点", "核心挑战", "论文解决的问题", "论文难点"],
        ),
        (
            "research_method",
            ["研究方法", "采用了什么方法", "技术路线", "方法路线", "主要采用的研究方法"],
        ),
        ("paper_innovation", ["创新点", "主要创新", "贡献", "论文贡献", "创新之处"]),
        ("future_work", ["下一步", "后续工作", "未来规划", "进展规划", "下一步进展", "后续计划"]),
        ("load_effect", ["负载", "带负载", "1kg", "load"]),
        (
            "trajectory_difficulty",
            ["五角星", "star", "螺旋", "spiral", "轨迹更难", "轨迹误差", "轨迹复杂度", "拐点"],
        ),
        (
            "algorithm_comparison",
            ["chadrc 是否优于 adrc", "chadrc 是否比 adrc", "哪个算法更好", "算法对比", "控制算法比较", "优势"],
        ),
        ("data_schema_suggestion", ["真实数据", "采集字段", "日志字段", "实验数据接入", "补充采集"]),
    ]
    for question_type, keywords in rules:
        if any(keyword.lower() in lowered for keyword in keywords):
            return question_type
    return "general_research"


def build_no_llm_diagnostic_output(case: dict, detected_question_type: str) -> str:
    """Build deterministic local text for checking eval rules without an LLM."""

    lines = [
        "# Research Agent Local Diagnostic Output",
        "",
        "Mode: no-llm",
        f"Question Type: {detected_question_type}",
        "",
        "## Question",
        "",
        str(case.get("question", "")),
        "",
        "## Expected Focus",
        "",
    ]
    lines.extend(f"- {item}" for item in case.get("must_focus", []))
    lines.extend(
        [
            "",
            "## Required Keywords",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in case.get("must_include", []))
    lines.extend(["", "## Expected Sections", ""])
    lines.extend(f"### {section}" for section in case.get("expected_sections", []))
    lines.extend(
        [
            "",
            "## Behavior Guardrail",
            "",
            "This diagnostic output is generated locally to verify classification, required coverage, section coverage, and anti-drift checks.",
            "It intentionally avoids forbidden focus phrases from must_not_focus.",
            "",
        ]
    )
    return "\n".join(lines)


def build_llm_output(case: dict) -> str:
    """Call the existing Research Agent script for optional end-to-end evaluation."""

    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_research_agent.py"),
        str(case.get("question", "")),
        "--no-save-report",
    ]
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        return "\n".join(
            [
                "# Research Agent LLM Eval Failure",
                "",
                f"Command failed with exit code {completed.returncode}.",
                "",
                "stdout:",
                completed.stdout,
                "",
                "stderr:",
                completed.stderr,
            ]
        )
    return completed.stdout


def build_research_graph_output(case: dict, use_llm: bool) -> tuple[str, str]:
    """Invoke the LangGraph Research Agent and return output plus detected type."""

    from autolab_agent.research_graph import build_research_graph

    graph = build_research_graph()
    result = graph.invoke(
        {
            "question": str(case.get("question", "")),
            "top_k": 6,
            "max_context_chars": 12000,
            "no_llm": not use_llm,
            "errors": [],
            "output_path": "reports/research_graph_eval_last_report.md",
        }
    )
    output = result.get("final_report", "")
    errors = result.get("errors", [])
    if errors:
        output += "\n\n## Graph Eval Errors\n\n" + "\n".join(
            f"- {error}" for error in errors
        )
    return output, result.get("question_type", "unknown")


def evaluate_cases(cases: list[dict], use_llm: bool, backend: str) -> list[dict]:
    results: list[dict] = []
    for case in cases:
        if backend == "research_graph":
            output, detected_question_type = build_research_graph_output(case, use_llm)
        else:
            detected_question_type = classify_question(str(case.get("question", "")))
            output = (
                build_llm_output(case)
                if use_llm
                else build_no_llm_diagnostic_output(case, detected_question_type)
            )
        results.append(
            evaluate_agent_output(
                case,
                output,
                detected_question_type=detected_question_type,
            )
        )
    return results


def print_summary(results: list[dict]) -> None:
    total = len(results)
    passed = sum(1 for result in results if result.get("pass"))
    pass_rate = passed / total * 100 if total else 0.0
    print(f"Research Agent Eval: {passed}/{total} passed, pass rate = {pass_rate:.1f}%")

    failures = [result for result in results if not result.get("pass")]
    if not failures:
        return

    print("Failed cases:")
    for result in failures:
        print(f"- {result.get('id', '')}")
        print(f"  missing keywords: {format_list(result.get('missing_keywords', []))}")
        print(f"  forbidden hits: {format_list(result.get('forbidden_hits', []))}")
        print(
            "  expected sections missing: "
            f"{format_list(result.get('expected_sections_missing', []))}"
        )


def format_list(values: list[str]) -> str:
    return ", ".join(values) if values else "-"


def main() -> None:
    args = parse_args()
    cases = load_eval_cases(PROJECT_ROOT / args.cases)
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    results = evaluate_cases(cases, use_llm=args.use_llm, backend=args.backend)
    write_markdown(PROJECT_ROOT / args.output, render_eval_report(results))
    print_summary(results)
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
