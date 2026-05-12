from __future__ import annotations

from pathlib import Path

import pandas as pd


def classify_research_question(question: str) -> str:
    """Classify a research question so evals can catch answer drift."""

    lowered = str(question).lower()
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
            [
                "用到了哪些算法",
                "使用了哪些算法",
                "算法列表",
                "控制算法有哪些",
                "实验过程中用到了哪些算法",
            ],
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
            [
                "控制效果",
                "不同算法效果",
                "控制性能",
                "算法表现",
                "控制效果怎么样",
                "运行效果",
                "跟踪效果",
            ],
        ),
        (
            "evaluation_method",
            [
                "如何观测",
                "如何评估",
                "运行结果",
                "观测结果",
                "评估方法",
                "评价指标",
                "如何分析结果",
                "怎么评估控制算法",
            ],
        ),
        (
            "result_quality_judgement",
            [
                "结果好坏",
                "如何评价实验结果",
                "实验结果是否好",
                "判断标准",
                "结果优劣",
                "好坏判断",
            ],
        ),
        (
            "paper_core_problem",
            [
                "核心问题",
                "难点",
                "解决了什么问题",
                "研究难点",
                "核心挑战",
                "论文解决的问题",
                "论文难点",
            ],
        ),
        (
            "research_method",
            [
                "研究方法",
                "采用了什么方法",
                "技术路线",
                "方法路线",
                "主要采用的研究方法",
            ],
        ),
        (
            "paper_innovation",
            ["创新点", "主要创新", "贡献", "论文贡献", "创新之处"],
        ),
        (
            "future_work",
            ["下一步", "后续工作", "未来规划", "进展规划", "下一步进展", "后续计划"],
        ),
        ("load_effect", ["负载", "带负载", "1kg", "load"]),
        (
            "trajectory_difficulty",
            ["五角星", "star", "螺旋", "spiral", "轨迹更难", "轨迹误差", "轨迹复杂度", "拐点"],
        ),
        (
            "algorithm_comparison",
            [
                "chadrc 是否优于 adrc",
                "chadrc 是否比 adrc",
                "哪个算法更好",
                "算法对比",
                "控制算法比较",
                "优势",
                "主要区别",
            ],
        ),
        ("data_schema_suggestion", ["真实数据", "采集字段", "日志字段", "实验数据接入"]),
    ]

    for question_type, keywords in rules:
        if any(keyword.lower() in lowered for keyword in keywords):
            return question_type
    return "general_research"


def read_text_if_exists(path: Path) -> str:
    """Read a text file with UTF-8 BOM compatibility, or return an empty string."""

    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8")


def load_batch_summary(path: Path) -> str:
    """Load batch_summary.csv and return a compact Markdown summary."""

    if not path.exists():
        return "batch_summary.csv not found"

    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.empty:
        return "batch_summary.csv is empty"

    preferred_columns = [
        "experiment_id",
        "algorithm",
        "trajectory_type",
        "load_kg",
        "rmse_x",
        "rmse_y",
        "rmse_z",
        "e_rms",
        "e_avg",
        "max_error",
        "max_error_time",
    ]
    existing_columns = [column for column in preferred_columns if column in df.columns]
    summary_df = df[existing_columns].copy()

    numeric_columns = summary_df.select_dtypes(include="number").columns
    summary_df[numeric_columns] = summary_df[numeric_columns].round(3)
    return dataframe_to_markdown(summary_df)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a small DataFrame as Markdown without optional tabulate dependency."""

    def cell_text(value: object) -> str:
        text = str(value)
        return text.replace("|", "\\|")

    headers = [cell_text(column) for column in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(cell_text(value) for value in row) + " |")
    return "\n".join(lines)


def load_algorithm_comparison(path: Path) -> str:
    text = read_text_if_exists(path)
    if not text:
        return "algorithm_comparison.md not found"
    return text


def load_safety_report(path: Path) -> str:
    text = read_text_if_exists(path)
    if not text:
        return "safety_check_report.md not found"
    return text


def build_research_context(
    question: str,
    rag_results: list[dict],
    batch_summary: str,
    algorithm_comparison: str,
    safety_report: str,
    max_chars: int = 12000,
) -> str:
    """Build bounded context for the research assistant."""

    paper_blocks: list[str] = []
    for index, result in enumerate(rag_results, start=1):
        paper_blocks.append(
            "\n".join(
                [
                    f"[Paper Chunk {index}]",
                    f"source: {result['source']}",
                    f"page: {result['page']}",
                    f"chunk_id: {result['chunk_id']}",
                    f"score: {float(result['score']):.4f}",
                    "text:",
                    str(result["text"]),
                ]
            )
        )

    context = "\n\n".join(
        [
            "# User Research Question",
            question,
            "",
            "# Paper Evidence Chunks",
            "\n\n".join(paper_blocks) or "No paper chunks were retrieved.",
            "",
            "# Batch Experiment Summary",
            batch_summary or "batch_summary.csv not found",
            "",
            "# Algorithm Comparison",
            algorithm_comparison or "algorithm_comparison.md not found",
            "",
            "# Safety Check Summary",
            safety_report or "safety_check_report.md not found",
        ]
    )

    if len(context) <= max_chars:
        return context
    return context[:max_chars] + "\n\n[Context truncated due to max_chars limit.]"


def build_research_prompt(question: str, context: str) -> str:
    return f"""你是气动平移机器人控制实验研究助手。
你需要基于论文证据、批量实验结果和安全检查报告，生成研究分析报告。

必须遵守：
- 不能编造论文没有提供的信息。
- 不能编造实验数据。
- 如果某部分信息缺失，必须明确说明。
- 不能建议 LLM 直接控制硬件。
- 所有真实硬件实验前必须经过 Safety Checker 和人工确认。

报告格式：

# Research Assistant Report

## 1. Research Question

复述用户问题。

## 2. Paper-based Evidence

总结论文片段提供的依据。
必须引用：
[source: 文件名, page: 页码, chunk: chunk_id]

## 3. Experiment Data Findings

基于 batch_summary 和 algorithm_comparison 总结：
- 哪个算法 eAvg 更小
- 哪些轨迹或负载误差更大
- 是否支持 CHADRC 优于 ADRC 的初步判断

如果没有 batch_summary，要说明无法做实验数据判断。

## 4. Safety Considerations

基于 safety_report 总结：
- 当前配置是否安全
- 是否需要人工确认
- 哪些参数需要注意

## 5. Integrated Conclusion

综合论文和实验数据回答用户问题。
要明确区分：
- 论文支持的结论
- 当前模拟/实验数据支持的结论
- 仍需真实实验验证的部分

## 6. Next Experiment Plan

给出 3-5 条可执行实验建议。
要求：
- 每条建议都以动词开头
- 每次只改变一个变量
- 包含要采集哪些字段
- 包含如何判断结果是否改善
- 包含 Safety Checker 和人工确认

## 7. Limitations

说明当前分析限制：
- RAG 片段可能不完整
- 公式提取可能乱码
- 当前批量数据可能是模拟数据
- 真实平台实验需要进一步验证

用户研究问题：
{question}

可用上下文：
{context}
"""


def answer_research_question(
    question: str,
    rag_results: list[dict],
    llm,
    batch_summary: str = "",
    algorithm_comparison: str = "",
    safety_report: str = "",
    max_chars: int = 12000,
) -> str:
    context = build_research_context(
        question=question,
        rag_results=rag_results,
        batch_summary=batch_summary,
        algorithm_comparison=algorithm_comparison,
        safety_report=safety_report,
        max_chars=max_chars,
    )
    prompt = build_research_prompt(question, context)
    response = llm.invoke(prompt)
    return response.content
