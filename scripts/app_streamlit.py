from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.paper_rag import format_retrieval_results, retrieve
from autolab_agent.research_graph import build_research_graph


REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

APP_TITLE = "气动平移机器人实验研究辅助 Agent"
SAFETY_BOUNDARY_TEXT = (
    "安全边界：仅用于研究辅助和离线分析；不直接控制真实硬件；"
    "高风险建议需要 Safety Checker 安全检查和人工确认。"
)
SAFETY_STOP_TEXT = "流程已阻断，需要修正危险项并人工确认。"
RL_DESIGN_ONLY_TEXT = "RL 参数优化：后续设计，当前尚未实现训练与自动调参闭环。"
ARCHITECTURE_TEXT = """用户问题
  -> 任务分类
  -> Paper RAG / Experiment Analysis / Safety Checker
  -> 证据与安全判断
  -> LangGraph Research Agent 工作流
  -> 可追溯研究报告"""

CORE_METRIC_COLUMNS = [
    "rmse_x",
    "rmse_y",
    "rmse_z",
    "e_avg",
    "max_error",
    "max_error_time",
]


def sanitize_message(message: str, max_chars: int = 1200) -> str:
    cleaned = str(message).replace(str(PROJECT_ROOT), "<project-root>")
    safe_lines = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped.startswith("Traceback ") or stripped.startswith('File "'):
            continue
        safe_lines.append(line)
    cleaned = "\n".join(safe_lines).strip()
    if len(cleaned) > max_chars:
        return cleaned[:max_chars].rstrip() + "\n... [output truncated]"
    return cleaned


def render_safety_boundary() -> None:
    st.warning(SAFETY_BOUNDARY_TEXT)


def report_mentions_danger(content: str) -> bool:
    lowered = content.lower()
    return "danger" in lowered or "危险" in content


def read_text(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8")


def show_markdown_file(path: Path, missing_hint: str) -> None:
    content = read_text(path)
    if content is None:
        st.info(missing_hint)
        return
    st.markdown(content)


def show_image(path: Path, missing_hint: str) -> None:
    if not path.exists():
        st.info(missing_hint)
        return
    st.image(str(path), width="stretch")


def show_csv(path: Path, missing_hint: str) -> None:
    if not path.exists():
        st.info(missing_hint)
        return
    try:
        dataframe = pd.read_csv(path, encoding="utf-8-sig")
        if dataframe.empty:
            st.error(
                "Experiment Analysis output is empty. "
                "Regenerate the analysis before using these results."
            )
            return
        present_core_metrics = [
            column for column in CORE_METRIC_COLUMNS if column in dataframe.columns
        ]
        if present_core_metrics:
            metric_values = dataframe[present_core_metrics].apply(
                pd.to_numeric,
                errors="coerce",
            )
            invalid_metrics = metric_values.isna().any().any()
            invalid_metrics = invalid_metrics or metric_values.isin(
                [float("inf"), float("-inf")]
            ).any().any()
            if invalid_metrics:
                st.error(
                    "Experiment Analysis output contains invalid required metrics. "
                    "Regenerate the analysis before using these results."
                )
                return
        if "e_rms" in dataframe.columns and dataframe["e_rms"].isna().any():
            st.warning("Drive eRMS is unavailable for at least one row.")
        st.dataframe(dataframe, width="stretch")
    except Exception as exc:
        st.error(f"Failed to read CSV: {sanitize_message(str(exc))}")


def run_command(command: list[str]) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return completed.returncode, completed.stdout, completed.stderr
    except Exception as exc:
        return 1, "", sanitize_message(str(exc))


def overview_page() -> None:
    st.title(APP_TITLE)
    st.caption("pneumatic-robot-agent | offline research assistant")
    st.write(
        "面向气动平移机器人控制实验的外环研究辅助系统，聚焦 Paper RAG、"
        "Experiment Analysis、Safety Checker、LangGraph Research Agent 和 Behavior Eval。"
    )
    st.subheader("系统架构")
    st.code(ARCHITECTURE_TEXT, language="text")
    st.info(RL_DESIGN_ONLY_TEXT)


def trajectory_page() -> None:
    st.title("Experiment Analysis - Trajectory")
    show_markdown_file(
        REPORTS_DIR / "trajectory_report.md",
        "Run: python scripts/analyze_trajectory_log.py",
    )
    show_image(
        OUTPUTS_DIR / "trajectory_error.png",
        "Run: python scripts/analyze_trajectory_log.py to generate trajectory_error.png",
    )


def batch_page() -> None:
    st.title("Experiment Analysis - Batch")
    st.subheader("Batch Summary CSV")
    show_csv(
        REPORTS_DIR / "batch_summary.csv",
        "Run: python scripts/make_batch_sample_logs.py, then python scripts/batch_analyze_logs.py",
    )
    st.subheader("Algorithm Comparison")
    show_markdown_file(
        REPORTS_DIR / "algorithm_comparison.md",
        "Run: python scripts/batch_analyze_logs.py",
    )
    st.subheader("Batch Analysis Report")
    show_markdown_file(
        REPORTS_DIR / "batch_analysis_report.md",
        "Run: python scripts/batch_analyze_logs.py",
    )
    st.subheader("Figures")
    show_image(
        OUTPUTS_DIR / "batch_eavg_comparison.png",
        "Run: python scripts/batch_analyze_logs.py",
    )
    show_image(
        OUTPUTS_DIR / "batch_rmse_axis_comparison.png",
        "Run: python scripts/batch_analyze_logs.py",
    )


def safety_page() -> None:
    st.title("Safety Checker")
    st.warning("Real hardware experiments require Safety Checker review and human confirmation.")
    report_path = REPORTS_DIR / "safety_check_report.md"
    content = read_text(report_path)
    if content is None:
        st.info("Run: python scripts/check_experiment_config.py")
        return
    if report_mentions_danger(content):
        st.error(SAFETY_STOP_TEXT)
    st.markdown(content)


def paper_rag_page() -> None:
    st.title("Paper RAG")
    st.info(
        "本地检索只返回片段，不会自动总结；如需综合回答，请使用 LangGraph Research Agent 页面。"
    )
    question = st.text_input(
        "Local retrieval query",
        value="CHADRC 控制方法解决了哪些问题？",
    )
    top_k = st.slider("Top-k", min_value=1, max_value=10, value=5)
    if st.button("Retrieve locally"):
        try:
            results = retrieve(question, PROJECT_ROOT / "data" / "rag_index", top_k=top_k)
            st.caption("Results include source, page, chunk_id, and score.")
            st.text(format_retrieval_results(results, max_chars=1000))
            st.caption(
                "如果结果包含目录、封面或公式乱码较多，可以增大 top-k，或使用更具体的问题。"
            )
        except FileNotFoundError:
            st.info("Please run: python scripts/build_paper_index.py")
        except Exception as exc:
            st.error(f"Retrieval failed: {sanitize_message(str(exc))}")


def research_graph_page() -> None:
    st.title("LangGraph Research Agent")
    question = st.text_input(
        "Research question",
        value="介绍一下这个气动机器人实验平台具体包括哪几个部分？",
    )
    if st.button("Run LangGraph locally"):
        try:
            graph = build_research_graph()
            result = graph.invoke(
                {
                    "question": question,
                    "top_k": 6,
                    "max_context_chars": 12000,
                    "no_llm": True,
                    "errors": [],
                    "output_path": "reports/research_graph_report.md",
                }
            )
            st.write(f"Question type: `{result.get('question_type', '')}`")
            st.write(f"Evidence quality: `{result.get('evidence_quality', '')}`")
            if result.get("safety_status") == "danger":
                st.error(SAFETY_STOP_TEXT)
            errors = result.get("errors", [])
            if errors:
                st.warning(
                    "Errors:\n"
                    + "\n".join(f"- {sanitize_message(str(error))}" for error in errors)
                )
            else:
                st.success("Errors: none")
        except Exception as exc:
            st.error(f"LangGraph run failed: {sanitize_message(str(exc))}")

    st.subheader("Research Graph Report")
    show_markdown_file(
        REPORTS_DIR / "research_graph_report.md",
        "Run the graph from this page or use: python scripts/run_research_graph.py --no-llm",
    )


def basic_qa_page() -> None:
    st.title("Basic QA")
    st.write(
        "面向初学者的本地科研问答入口。这里默认使用 LangGraph Research Agent 的 no-LLM 模式，"
        "不会调用 Gemini，也不会读取 .env。"
    )
    questions = [
        "这个气动平移机器人实验平台由哪些硬件部分组成？每个部分分别起什么作用？",
        "实验平台中的空气压缩机、比例阀、气缸、位移传感器和控制器之间是什么关系？",
        "如果我是第一次做这个气动机器人实验，完整实验操作流程应该怎么安排？",
        "从实验准备、运行控制算法、采集日志到离线分析，完整步骤是什么？",
        "ADRC 的基本原理是什么？为什么它适合处理气动系统中的扰动？",
        "CHADRC 的基本思想是什么？它相比普通 ADRC 做了哪些增强？",
        "ADRC 和 CHADRC 在这个气动平移机器人实验中的主要区别是什么？",
        "结合批量实验结果，CHADRC 相比 ADRC 的优势体现在哪些轨迹和负载条件下？",
        "为什么五角星轨迹通常比螺旋轨迹更容易产生较大跟踪误差？",
        "为什么带负载实验会使气动平移机器人的轨迹误差增大？",
        "实验中应该观测哪些信号来评估控制算法运行结果？",
        "如何根据 RMSE、eRMS、eAvg、最大误差和最大误差时刻判断实验结果好坏？",
        "真实硬件实验前，Safety Checker 应该重点检查哪些参数？",
        "为什么不能让 LLM 直接控制比例阀、气缸或真实机器人硬件？",
        "这篇论文主要解决了气动平移机器人控制中的哪些核心难点？采用了哪些研究方法？",
        "这篇论文的主要创新点是什么？后续还可以从哪些方向继续推进？",
    ]
    question = st.selectbox("Choose a question", questions)
    if st.button("Run Basic QA"):
        try:
            graph = build_research_graph()
            result = graph.invoke(
                {
                    "question": question,
                    "top_k": 6,
                    "max_context_chars": 12000,
                    "no_llm": True,
                    "errors": [],
                    "output_path": "reports/research_graph_report.md",
                }
            )
            st.write(f"Question type: `{result.get('question_type', '')}`")
            st.write(f"Evidence quality: `{result.get('evidence_quality', '')}`")
            if result.get("safety_status") == "danger":
                st.error(SAFETY_STOP_TEXT)
            errors = result.get("errors", [])
            if errors:
                st.warning(
                    "Errors:\n"
                    + "\n".join(f"- {sanitize_message(str(error))}" for error in errors)
                )
            else:
                st.success("Errors: none")
        except Exception as exc:
            st.error(f"Basic QA failed: {sanitize_message(str(exc))}")

    st.subheader("Research Graph Report")
    show_markdown_file(
        REPORTS_DIR / "research_graph_report.md",
        "Click Run Basic QA or use: python scripts/run_research_graph.py \"实验平台的硬件组成部分有哪些？\" --no-llm",
    )


def behavior_eval_page() -> None:
    st.title("Behavior Eval")
    if st.button("Run Research Graph Behavior Eval"):
        returncode, stdout, stderr = run_command(
            [
                sys.executable,
                "scripts/run_research_agent_eval.py",
                "--backend",
                "research_graph",
            ]
        )
        if returncode == 0:
            st.success(sanitize_message(stdout))
        else:
            st.error(sanitize_message(stdout + "\n" + stderr))

    show_markdown_file(
        REPORTS_DIR / "research_agent_eval_report.md",
        "Run: python scripts/run_research_agent_eval.py --backend research_graph",
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Experiment Analysis - Trajectory",
            "Experiment Analysis - Batch",
            "Safety Checker",
            "Paper RAG",
            "LangGraph Research Agent",
            "Basic QA",
            "Behavior Eval",
        ],
    )

    render_safety_boundary()

    if page == "Overview":
        overview_page()
    elif page == "Experiment Analysis - Trajectory":
        trajectory_page()
    elif page == "Experiment Analysis - Batch":
        batch_page()
    elif page == "Safety Checker":
        safety_page()
    elif page == "Paper RAG":
        paper_rag_page()
    elif page == "LangGraph Research Agent":
        research_graph_page()
    elif page == "Basic QA":
        basic_qa_page()
    elif page == "Behavior Eval":
        behavior_eval_page()


if __name__ == "__main__":
    main()
