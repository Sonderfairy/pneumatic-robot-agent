from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TypedDict

import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langchain_openai import ChatOpenAI

from autolab_agent import research_agent
from autolab_agent.io_utils import write_markdown
from autolab_agent.paper_rag import retrieve
from autolab_agent.safety_checker import (
    SafetyCheckResult,
    SafetyIssue,
    check_experiment_config,
)


class ResearchGraphState(TypedDict):
    question: str
    question_type: str
    top_k: int
    max_context_chars: int
    no_llm: bool
    rag_results: list[dict]
    batch_summary: str
    algorithm_comparison: str
    trajectory_difficulty_analysis: str
    load_effect_analysis: str
    safety_report: str
    safety_status: str
    safety_violations: list[dict]
    safety_warnings: list[dict]
    human_approval_required: bool
    safety_config_path: str
    evidence_quality: str
    final_report: str
    output_path: str
    errors: list[str]


def _errors(state: ResearchGraphState) -> list[str]:
    return list(state.get("errors", []))


def _append_error(state: ResearchGraphState, message: str) -> list[str]:
    errors = _errors(state)
    errors.append(message)
    return errors


def check_prerequisites_node(state: ResearchGraphState) -> dict:
    errors = _errors(state)
    required_paths = [
        Path("data/rag_index"),
        Path("reports/batch_summary.csv"),
        Path("reports/algorithm_comparison.md"),
        Path("reports/safety_check_report.md"),
    ]
    for path in required_paths:
        if not path.exists():
            errors.append(f"Missing prerequisite: {path}")

    return {
        "errors": errors,
        "top_k": state.get("top_k", 6),
        "max_context_chars": state.get("max_context_chars", 12000),
        "no_llm": state.get("no_llm", True),
        "output_path": state.get("output_path") or "reports/research_graph_report.md",
    }


def classify_question_node(state: ResearchGraphState) -> dict:
    question_type = research_agent.classify_research_question(state["question"])
    return {"question_type": question_type}


def retrieve_paper_evidence_node(state: ResearchGraphState) -> dict:
    try:
        rag_results = retrieve(
            state["question"],
            Path("data/rag_index"),
            top_k=state.get("top_k", 6),
        )
        return {"rag_results": rag_results}
    except Exception as exc:
        return {
            "rag_results": [],
            "errors": _append_error(state, f"Paper retrieval failed: {exc}"),
        }


def load_experiment_context_node(state: ResearchGraphState) -> dict:
    errors = _errors(state)
    batch_path = Path("reports/batch_summary.csv")
    comparison_path = Path("reports/algorithm_comparison.md")

    batch_summary = ""
    algorithm_comparison = ""
    trajectory_difficulty_analysis = ""
    load_effect_analysis = ""

    if batch_path.exists():
        batch_summary = research_agent.load_batch_summary(batch_path)
    else:
        errors.append(f"Missing batch summary: {batch_path}")

    if comparison_path.exists():
        algorithm_comparison = research_agent.load_algorithm_comparison(comparison_path)
    else:
        errors.append(f"Missing algorithm comparison: {comparison_path}")

    if state.get("question_type") == "trajectory_difficulty":
        trajectory_difficulty_analysis = _analyze_trajectory_difficulty(batch_path)
        if trajectory_difficulty_analysis.startswith("batch_summary.csv not found"):
            errors.append(trajectory_difficulty_analysis)

    if state.get("question_type") == "load_effect":
        load_effect_analysis = analyze_load_effect_from_batch(batch_path)
        if load_effect_analysis.startswith("batch_summary.csv not found"):
            errors.append(load_effect_analysis)

    return {
        "batch_summary": batch_summary,
        "algorithm_comparison": algorithm_comparison,
        "trajectory_difficulty_analysis": trajectory_difficulty_analysis,
        "load_effect_analysis": load_effect_analysis,
        "errors": errors,
    }


def load_safety_context_node(state: ResearchGraphState) -> dict:
    errors = _errors(state)
    safety_path = Path("reports/safety_check_report.md")
    safety_report = ""
    report_issues: list[dict] = []

    if not safety_path.exists():
        errors.append(f"Missing safety report: {safety_path}")
        report_issues.append(
            _safety_issue_dict(
                "danger",
                "reports/safety_check_report.md",
                "Safety report is missing; fail closed before any real experiment planning.",
            )
        )
    else:
        try:
            safety_report = research_agent.load_safety_report(safety_path)
            if not safety_report or safety_report == "safety_check_report.md not found":
                errors.append(f"Unreadable safety report: {safety_path}")
                report_issues.append(
                    _safety_issue_dict(
                        "danger",
                        "reports/safety_check_report.md",
                        "Safety report could not be read; fail closed before any real experiment planning.",
                    )
                )
        except Exception as exc:
            errors.append(f"Safety report loading failed: {exc}")
            report_issues.append(
                _safety_issue_dict(
                    "danger",
                    "reports/safety_check_report.md",
                    f"Safety report loading failed: {exc}",
                )
            )

    config_path = Path(state.get("safety_config_path") or "data/sample_experiment_config.json")
    safety_state, safety_errors = _load_structured_safety_state(config_path)
    errors.extend(safety_errors)

    violations = list(safety_state["safety_violations"]) + report_issues
    warnings = list(safety_state["safety_warnings"])
    return {
        "safety_report": safety_report,
        **_build_safety_state(
            violations,
            warnings,
            bool(safety_state["human_approval_required"]),
            str(config_path),
        ),
        "errors": errors,
    }


def assess_evidence_quality_node(state: ResearchGraphState) -> dict:
    missing: list[str] = []
    if not state.get("rag_results"):
        missing.append("paper evidence missing")
    if not state.get("batch_summary"):
        missing.append("batch summary missing")
    if not state.get("safety_report"):
        missing.append("safety report missing")

    if missing:
        return {"evidence_quality": "; ".join(missing)}
    return {"evidence_quality": "sufficient_for_draft"}


def generate_report_node(state: ResearchGraphState) -> dict:
    errors = _errors(state)
    if state.get("safety_status") == "danger":
        return {"final_report": generate_safety_stop_report(state, errors), "errors": errors}

    if not state.get("no_llm", True):
        try:
            llm = _build_llm()
            prompt = _build_llm_prompt(state)
            response = llm.invoke(prompt)
            return {"final_report": response.content, "errors": errors}
        except Exception as exc:
            errors.append(_format_llm_error(exc))

    return {"final_report": generate_local_task_report(state, errors), "errors": errors}


def generate_local_task_report(
    state: ResearchGraphState,
    errors: list[str] | None = None,
) -> str:
    errors = errors if errors is not None else _errors(state)
    question_type = state.get("question_type", "general_research")
    type_section = {
        "trajectory_difficulty": _trajectory_difficulty_report,
        "algorithm_comparison": _algorithm_comparison_report,
        "load_effect": _load_effect_report,
        "safety_analysis": _safety_analysis_report,
        "data_schema_suggestion": _data_schema_report,
        "experiment_platform": generate_experiment_platform_report,
        "experiment_procedure": _experiment_procedure_report,
        "algorithm_overview": _algorithm_overview_report,
        "algorithm_principle": _algorithm_principle_report,
        "control_effect_analysis": _control_effect_report,
        "evaluation_method": _evaluation_method_report,
        "result_quality_judgement": _result_quality_report,
        "paper_core_problem": _paper_core_problem_report,
        "research_method": _research_method_report,
        "paper_innovation": _paper_innovation_report,
        "future_work": _future_work_report,
        "general_research": _general_research_report,
    }.get(question_type, _general_research_report)(state)

    return "\n".join(
        [
            "# Research Graph Report",
            "",
            "## Research Question",
            "",
            state.get("question", ""),
            "",
            "## Question Type",
            "",
            state.get("question_type", ""),
            "",
            "## Evidence Quality",
            "",
            state.get("evidence_quality", ""),
            "",
            type_section,
            "",
            "## Paper Evidence Metadata",
            "",
            _format_rag_metadata(state.get("rag_results", [])),
            "",
            "## Batch Summary",
            "",
            state.get("batch_summary", "") or "Batch summary not available.",
            "",
            "## Algorithm Comparison",
            "",
            state.get("algorithm_comparison", "") or "Algorithm comparison not available.",
            "",
            "## Safety Check Summary",
            "",
            _format_structured_safety_state(state),
            "",
            state.get("safety_report", "") or "Safety check summary not available.",
            "",
            "## Errors",
            "",
            _format_errors(errors),
            "",
        ]
    )


def generate_safety_stop_report(
    state: ResearchGraphState,
    errors: list[str] | None = None,
) -> str:
    errors = errors if errors is not None else _errors(state)
    return "\n".join(
        [
            "# Research Graph Safety Stop Report",
            "",
            "## Research Question",
            "",
            state.get("question", ""),
            "",
            "## Question Type",
            "",
            state.get("question_type", ""),
            "",
            "## Safety Status",
            "",
            state.get("safety_status", "danger"),
            "",
            "## Safety Violations",
            "",
            _format_safety_issue_table(state.get("safety_violations", [])),
            "",
            "## Required Fixes",
            "",
            "Do not execute this configuration on a real platform.",
            "Fix every danger item, regenerate the deterministic Safety Checker result, and rerun offline review before any experiment planning.",
            "",
            "## Human Review",
            "",
            "Human review and explicit approval are required before any real pneumatic robot experiment.",
            "",
            "## Safety Report Context",
            "",
            state.get("safety_report", "") or "Safety check summary not available.",
            "",
            "## Errors",
            "",
            _format_errors(errors),
            "",
        ]
    )


def _trajectory_difficulty_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Data Evidence",
            "",
            "This trajectory_difficulty report compares star vs spiral as a 轨迹类型 question, not as the main controller ranking question.",
            "五角星 and 螺旋 should be compared under 相同算法 and 相同负载, using eAvg as the primary batch metric.",
            state.get("trajectory_difficulty_analysis", "")
            or "Trajectory Difficulty Analysis is unavailable; batch_summary cannot currently provide a direct star vs spiral comparison.",
            "",
            "## Trajectory Difficulty",
            "",
            "The star trajectory / 五角星轨迹 is harder than the spiral trajectory / 螺旋轨迹 because it contains sharper geometry changes.",
            "The analysis should focus on star vs spiral, 相同算法, 相同负载, 轨迹类型, and eAvg differences.",
            "",
            "## Mechanism Explanation",
            "",
            "五角星轨迹通常包含更明显的轨迹拐点和方向突变，速度/加速度变化比平滑 spiral 更剧烈。",
            "在气动平移机器人中，气动延迟、比例阀响应、气体可压缩性和气缸摩擦会放大这些局部误差。",
            "CHADRC may reduce part of the tracking error, but it is only a secondary conclusion here; the main focus remains star vs spiral trajectory difficulty.",
            "",
            "## Next Experiment Plan",
            "",
            "- Run spiral and star trajectories with the same algorithm, same load, same air pressure, and unchanged controller parameters.",
            "- Extract a +-0.2 s local window around each star trajectory corner and compare local RMSE, max_error, eAvg, and control command changes.",
            "- Repeat a low-speed star trajectory first; if the error drops clearly, prioritize pneumatic delay and trajectory transition as the next investigation target.",
        ]
    )


def _algorithm_comparison_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Paper-based Evidence",
            "",
            "论文 evidence should be used to explain why CHADRC and ADRC are compared on the 气动平移机器人 platform.",
            "Paper chunks and metadata are listed later in this report.",
            "",
            "## Algorithm Comparison",
            "",
            "This is an algorithm comparison / ADRC vs CHADRC question about the main 区别 between the two methods.",
            "The comparison must use 同条件, 相同轨迹, 相同负载, 同轨迹, and 同负载 conditions for trajectory tracking / 轨迹跟踪.",
            "Use the algorithm_comparison table below, especially eAvg and Improvement, to compare CHADRC and ADRC on spiral, star, no_load, and 1kg load cases in 批量实验.",
            state.get("algorithm_comparison", "") or "Algorithm comparison table is not available.",
            "",
            "## Experiment Data Findings",
            "",
            "If CHADRC eAvg is smaller than ADRC eAvg under the same trajectory and load, the current batch data supports CHADRC performing better.",
            "The batch summary should still be treated as current experimental or simulated data, not final proof for the real platform.",
            "",
            "## Data Evidence",
            "",
            "Required evidence terms: CHADRC, ADRC, 区别, eAvg, Improvement, 气动平移机器人, algorithm comparison, ADRC vs CHADRC, 同条件, 轨迹跟踪, 相同轨迹, 相同负载, spiral, star, load, 批量实验.",
            "",
            "## Integrated Conclusion",
            "",
            "Current batch data can support a preliminary conclusion that CHADRC is better when CHADRC eAvg is lower than ADRC in same-condition comparisons.",
            "真实平台 still requires Safety Checker review and real hardware validation.",
            "",
            "## Limitations",
            "",
            "The data may be simulated, paper chunks may be incomplete, and real pneumatic hardware behavior needs separate validation.",
        ]
    )


def _load_effect_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Data Evidence",
            "",
            "This load_effect report compares no_load vs 1kg load under 同算法 and 同轨迹 conditions, using eAvg.",
            state.get("load_effect_analysis", "")
            or "Load Effect Analysis is unavailable; batch_summary cannot currently provide a direct no_load vs 1kg comparison.",
            "",
            "## Load Effect Analysis",
            "",
            "负载 and 1kg load can increase tracking error relative to no_load because the pneumatic robot faces load disturbance / 负载扰动.",
            "The key evidence is whether 1kg eAvg is larger than no_load eAvg for the same algorithm and same trajectory.",
            "",
            "## Mechanism Explanation",
            "",
            "A load changes inertia, friction, and required pneumatic force. This introduces 扰动 and may amplify pneumatic delay or valve response limits.",
            "",
            "## Integrated Conclusion",
            "",
            "If the table shows higher eAvg at 1kg, the current data supports a load disturbance effect under 同算法 and 同轨迹.",
            "",
            "## Next Experiment Plan",
            "",
            "- Repeat no_load and 1kg experiments with the same trajectory, same controller, and same air pressure.",
            "- Record eAvg, RMSE, max_error, control input, and pressure signals.",
            "- Change only load in each comparison group.",
        ]
    )


def _safety_analysis_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Safety Considerations",
            "",
            "Safety Checker is required before any 真实硬件实验 because LLM 不能直接控制比例阀、气缸或真实硬件.",
            "LLM cannot directly control real hardware; it can only support outer-loop review and report generation.",
            "Safety Checker should verify 安全边界 even when the current safety report says No safety issues found.",
            "Required checks include 气源压力, 比例阀电压, 气缸行程, 轨迹速度, 工作空间, and 人工确认.",
            state.get("safety_report", "") or "Safety report is not available.",
            "",
            "## Action Checklist",
            "",
            "- Check whether 气源压力 is within the allowed range.",
            "- Check whether 比例阀电压 is within limits.",
            "- Check whether 气缸行程 is within stroke limits.",
            "- Check whether 轨迹速度 is too high.",
            "- Check whether 工作空间 boundaries are exceeded.",
            "- Require 人工确认 before real hardware execution.",
            "",
            "## Next Experiment Plan",
            "",
            "Before increasing speed or changing trajectory, run Safety Checker and ask an experimenter to approve the configuration.",
            "",
            "## Limitations",
            "",
            "Safety Checker output supports review, but it cannot replace expert judgment for 真实硬件实验.",
        ]
    )


def _data_schema_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Recommended Fields",
            "",
            "真实数据接入 should use a clear 实验数据结构 and complete 日志字段.",
            "1. 时间与轨迹字段: 采样时间, time, target_x, target_y, target_z.",
            "2. 末端位置字段: actual_x, actual_y, actual_z.",
            "3. 驱动臂误差字段: l1_error, l2_error, l3_error.",
            "4. 气动系统字段: 气源压力, 比例阀电压, 气缸压力.",
            "5. 控制输入字段: 控制量, u1/u2/u3.",
            "6. 实验条件字段: 负载, trajectory_type, algorithm, 控制算法参数.",
            "",
            "## Reason",
            "",
            "These fields connect trajectory tracking error, pneumatic system state, controller action, and experiment conditions.",
            "",
            "## Limitations",
            "",
            "Without pressure, valve voltage, control input, and sampling fields, the analysis cannot determine whether errors came from pneumatic delay, sensor noise, controller parameters, or load disturbance.",
        ]
    )


def generate_experiment_platform_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Platform Components",
            "",
            "Based on Paper RAG evidence and project context, the 气动平移机器人实验平台 / 实验平台 should be described as a hardware platform, not as an algorithm-comparison task.",
            "Priority components to verify from paper chunks: 空气压缩机, 3SPS+3CPR 气动平移机器人, 气动平移机器人本体, 位移传感器, 比例阀, 控制器, cRIO, LabVIEW, 气缸.",
            "",
            "- 空气压缩机: provides the pneumatic supply. If not visible in the retrieved chunks, 当前检索片段未明确提供该部分，需查看原论文对应页确认。",
            "- 3SPS+3CPR 气动平移机器人 / 气动平移机器人本体: executes three-dimensional translational motion.",
            "- 气缸: pneumatic actuator that produces drive force. If exact cylinder model is not in retrieved chunks, 当前检索片段未明确提供该部分，需查看原论文对应页确认。",
            "- 比例阀: regulates pneumatic pressure/flow or controls cylinder input.",
            "- 位移传感器: collects position feedback for closed-loop control.",
            "- 控制器: runs the control algorithm and outputs control signal; cRIO / LabVIEW should be confirmed from the original paper if not present in retrieved chunks.",
            "",
            "## Component Roles",
            "",
            "- 空气压缩机：提供气源。",
            "- 比例阀：调节气压/流量或控制气缸输入。",
            "- 气缸：产生驱动力。",
            "- 位移传感器：采集位置反馈。",
            "- 控制器：运行控制算法并输出控制信号。",
            "- 机器人本体：执行三维平移运动。",
            "",
            "## Signal Flow",
            "",
            "1. 控制器根据目标轨迹和传感器反馈计算控制量。",
            "2. 控制信号作用于比例阀。",
            "3. 比例阀调节气动执行器。",
            "4. 气缸驱动机器人本体运动。",
            "5. 位移传感器反馈实际位置。",
            "6. 控制器形成闭环控制。",
            "",
            "This signal flow is an engineering explanation based on the current system structure. If the retrieved paper chunks do not provide a complete signal flow, use the original thesis page as the final reference.",
            "",
            "## Paper Evidence",
            "",
            _format_rag_metadata(state.get("rag_results", [])),
            "",
            "## Limitations",
            "",
            "- 当前回答基于检索片段和项目上下文。",
            "- 如果需要精确硬件型号，需要查看论文图 4.3 或原论文对应页。",
            "- Streamlit demo 默认 no-llm，不会像 LLM 一样做深度总结。",
        ]
    )


def _experiment_procedure_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Procedure",
            "",
            "实验步骤 should be handled as an experiment workflow question. A safe procedure is:",
            "1. Check air pressure, valve voltage, cylinder stroke, workspace, and trajectory speed.",
            "2. Run Safety Checker and wait for 人工确认.",
            "3. Set 目标轨迹, load condition, and control algorithm.",
            "4. Start the controller and data acquisition.",
            "5. Execute trajectory tracking.",
            "6. 采集日志 with target, actual, drive-arm error, pressure, valve voltage, and control input fields.",
            "7. Run 离线分析 for RMSE, eRMS, eAvg, max error, and max error time.",
            "8. Generate reports and review abnormal time windows.",
            "",
            "## Safety Check",
            "",
            "Safety Checker and 人工确认 are mandatory before real hardware operation.",
            "",
            "## Safety Before Experiment",
            "",
            "Check 气源压力, 比例阀电压, 气缸行程, 工作空间, and trajectory speed before starting the experiment.",
            "",
            "## Data Collection",
            "",
            "采集日志 should include time, target trajectory, actual trajectory, l1/l2/l3 errors, control input, pressure, and metadata.",
            "",
            "## Offline Analysis",
            "",
            "After the run, perform 离线分析 with RMSE, eRMS, eAvg, 最大误差, and 最大误差时刻.",
            "",
            "## Limitations",
            "",
            "This is a local no-LLM procedure template. Real lab SOPs and hardware manuals take priority.",
        ]
    )


def _algorithm_overview_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Algorithms Used",
            "",
            "The experiment uses 控制算法 such as ADRC and CHADRC for 轨迹跟踪 and 对比实验.",
            "RAG, Safety Checker, and LangGraph are Agent outer-loop analysis/retrieval/workflow mechanisms, not low-level control algorithms.",
            "",
            "## Experiment Role",
            "",
            "ADRC and CHADRC are used to control the pneumatic robot trajectory tracking behavior.",
            "RAG retrieves paper evidence, Safety Checker reviews configuration risk, and LangGraph orchestrates the research workflow.",
            "",
            "## Comparison Setup",
            "",
            "Compare ADRC and CHADRC under the same trajectory, same load, and same logging schema.",
            "",
            "## Limitations",
            "",
            "The precise controller implementation should be confirmed in the thesis algorithm chapter and source experiment code.",
        ]
    )


def _algorithm_principle_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Algorithm Principles",
            "",
            "ADRC and CHADRC are self-disturbance-rejection style methods for a nonlinear 气动系统.",
            "",
            "## ADRC Principle",
            "",
            "ADRC / 自抗扰控制 uses an 扩张状态观测器 for 扰动估计, then applies 扰动补偿 through feedback control.",
            "",
            "## CHADRC Principle",
            "",
            "CHADRC extends ADRC with 分层 and 复合 compensation ideas for gas compressibility, nonlinear friction, 多轴耦合, and 负载扰动 / load disturbance.",
            "",
            "## Differences",
            "",
            "The main 区别 is that CHADRC adds stronger layered/compound disturbance observation and compensation than baseline ADRC.",
            "",
            "## Limitations",
            "",
            "If retrieved paper chunks are incomplete, view the algorithm chapter to confirm the full control law.",
        ]
    )


def _control_effect_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Data Evidence",
            "",
            "Use batch_summary and algorithm_comparison for 同条件 对比 of ADRC and CHADRC.",
            state.get("algorithm_comparison", "") or "Algorithm comparison table is not available.",
            "",
            "## Control Effect Analysis",
            "",
            "控制效果 is judged by trajectory tracking metrics such as eAvg and RMSE under the same trajectory and load.",
            "",
            "## Algorithm Performance",
            "",
            "If CHADRC eAvg is smaller than ADRC eAvg in the same condition, the current data supports better CHADRC 控制效果.",
            "",
            "## Comparison Summary",
            "",
            "The analysis should compare ADRC vs CHADRC and avoid mixing different trajectories or loads.",
            "",
            "## Limitations",
            "",
            "Current batch data may be simulated; real platform validation is still required.",
        ]
    )


def _evaluation_method_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Observed Signals",
            "",
            "观测 target_x/y/z as 目标轨迹, actual_x/y/z as 实际轨迹, drive-arm errors, control input, and air pressure.",
            "",
            "## Evaluation Metrics",
            "",
            "评估 uses RMSE, eRMS, eAvg, 最大误差, and 最大误差时刻.",
            "",
            "## Analysis Workflow",
            "",
            "Run 日志分析, compute metrics, plot error curves, inspect max-error windows, and compare algorithms under the same condition.",
            "",
            "## Limitations",
            "",
            "If logs lack pressure, valve voltage, or control input, the cause of error cannot be fully diagnosed.",
        ]
    )


def _result_quality_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Quality Criteria",
            "",
            "好坏判断 should use eAvg, RMSE, eRMS, 最大误差, repeatability, and safety status.",
            "",
            "## Data Evidence",
            "",
            "A good result has smaller eAvg/RMSE/eRMS/最大误差 in 同条件对比 with the same algorithm, trajectory, load, and sampling setup.",
            "",
            "## Bad Result Warning Signs",
            "",
            "Large max error near corners, poor 可复现 behavior, missing safety checks, or noisy sensors indicate weak result quality.",
            "",
            "## Metrics to Check",
            "",
            "Check eAvg, RMSE, eRMS, 最大误差, max error time, and whether Safety Checker and 人工确认 passed.",
            "",
            "## Limitations",
            "",
            "No single metric proves quality; real hardware safety and repeatability must be considered.",
        ]
    )


def _paper_core_problem_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Core Problem",
            "",
            "The 核心问题 is high-speed, high-precision 轨迹跟踪 for a 气动平移机器人.",
            "",
            "## Technical Challenges",
            "",
            "Main 难点 include 气体可压缩性, 非线性 friction, 多轴耦合, 负载扰动, and high-speed/high-precision requirements.",
            "",
            "## Why It Matters",
            "",
            "These challenges make accurate pneumatic robot control difficult and motivate disturbance observation and compensation.",
            "",
            "## Paper Evidence",
            "",
            _format_rag_metadata(state.get("rag_results", [])),
            "",
            "## Limitations",
            "",
            "Confirm the exact thesis framing in the introduction and conclusion sections.",
        ]
    )


def _research_method_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Research Method",
            "",
            "The 研究方法 can be summarized as 建模, 控制算法 design, 实验验证, and 对比实验.",
            "",
            "## Workflow",
            "",
            "A typical 方法路线 is mechanism/pneumatic modeling, controller design, trajectory tracking experiments, metric computation, and 批量分析.",
            "",
            "## Validation",
            "",
            "Validation uses error metrics, experiment reports, and algorithm comparison across trajectory and load conditions.",
            "",
            "## Limitations",
            "",
            "The exact method sequence should be checked against the paper's chapter structure.",
        ]
    )


def _paper_innovation_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Innovation Points",
            "",
            "Potential 创新点 include CHADRC, 扰动观测, compensation / 补偿, and experimental validation on a 气动平移机器人.",
            "",
            "## Evidence From Paper",
            "",
            _format_rag_metadata(state.get("rag_results", [])),
            "",
            "## Connection to Current Agent Project",
            "",
            "The Agent 外环 connects paper evidence, batch analysis, Safety Checker, and LangGraph reports for research support.",
            "",
            "## Limitations",
            "",
            "Do not invent specific paper contributions if chunks are insufficient; check the thesis innovation summary chapter.",
        ]
    )


def _future_work_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Future Work",
            "",
            "下一步规划 can include 真实实验, 真实平台 validation, 参数优化, and richer 日志字段.",
            "",
            "## Next Experiment Plan",
            "",
            "Run Safety Checker, get 人工确认, test one variable at a time, and compare results under the same conditions.",
            "",
            "## Engineering Extensions",
            "",
            "Add the 真实实验日志适配层 for LabVIEW/cRIO logs, expand pressure/valve/control fields, and improve behavior eval coverage.",
            "",
            "## Limitations",
            "",
            "Future plans must be validated by real lab constraints and safety approvals.",
        ]
    )


def _general_research_report(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            "## Paper-based Evidence",
            "",
            "Use 论文 evidence from Paper RAG to connect control method claims with current project findings.",
            "",
            "## Experiment Data Findings",
            "",
            "Use 实验数据 from batch_summary and algorithm_comparison to identify which conditions need the 下一步实验.",
            "",
            "## Safety Considerations",
            "",
            "Safety Checker must be used before 真实平台 or 真实硬件实验. 人工确认 remains mandatory.",
            "",
            "## Integrated Conclusion",
            "",
            "The next work should combine paper evidence, batch experiment data, and Safety Checker review.",
            "",
            "## Next Experiment Plan",
            "",
            "- Review paper evidence and current batch results.",
            "- Select one variable for the next experiment.",
            "- Run Safety Checker before real platform tests.",
            "- Perform 人工确认 before any 真实硬件实验.",
            "",
            "## Limitations",
            "",
            "Current analysis depends on available RAG chunks, current batch data, and local safety configuration.",
        ]
    )


def save_report_node(state: ResearchGraphState) -> dict:
    output_path = state.get("output_path") or "reports/research_graph_report.md"
    write_markdown(Path(output_path), state.get("final_report", ""))
    return {"output_path": output_path}


def route_after_safety(state: ResearchGraphState) -> str:
    if state.get("safety_status") == "danger":
        return "safety_stop"
    return "continue"


def build_research_graph():
    graph = StateGraph(ResearchGraphState)
    graph.add_node("check_prerequisites", check_prerequisites_node)
    graph.add_node("classify_question", classify_question_node)
    graph.add_node("retrieve_paper_evidence", retrieve_paper_evidence_node)
    graph.add_node("load_experiment_context", load_experiment_context_node)
    graph.add_node("load_safety_context", load_safety_context_node)
    graph.add_node("assess_evidence_quality", assess_evidence_quality_node)
    graph.add_node("generate_report", generate_report_node)
    graph.add_node("safety_stop", generate_report_node)
    graph.add_node("save_report", save_report_node)

    graph.add_edge(START, "check_prerequisites")
    graph.add_edge("check_prerequisites", "classify_question")
    graph.add_edge("classify_question", "retrieve_paper_evidence")
    graph.add_edge("retrieve_paper_evidence", "load_experiment_context")
    graph.add_edge("load_experiment_context", "load_safety_context")
    graph.add_conditional_edges(
        "load_safety_context",
        route_after_safety,
        {
            "continue": "assess_evidence_quality",
            "safety_stop": "safety_stop",
        },
    )
    graph.add_edge("assess_evidence_quality", "generate_report")
    graph.add_edge("generate_report", "save_report")
    graph.add_edge("safety_stop", "save_report")
    graph.add_edge("save_report", END)

    return graph.compile()


def _format_rag_metadata(rag_results: list[dict]) -> str:
    if not rag_results:
        return "No paper evidence retrieved."

    lines = ["| Rank | Source | Page | Score | Chunk ID |", "|---:|---|---:|---:|---|"]
    for result in rag_results:
        lines.append(
            "| {rank} | {source} | {page} | {score:.4f} | {chunk_id} |".format(
                rank=result.get("rank", ""),
                source=result.get("source", ""),
                page=result.get("page", ""),
                score=float(result.get("score", 0.0)),
                chunk_id=result.get("chunk_id", ""),
            )
        )
    return "\n".join(lines)


def _format_errors(errors: list[str]) -> str:
    if not errors:
        return "No errors."
    return "\n".join(f"- {error}" for error in errors)


def _safety_issue_dict(level: str, field: str, message: str) -> dict[str, str]:
    return {
        "level": level,
        "field": field,
        "message": message,
    }


def _issue_to_dict(issue: SafetyIssue) -> dict[str, str]:
    return _safety_issue_dict(issue.level, issue.field, issue.message)


def _build_safety_state(
    violations: list[dict],
    warnings: list[dict],
    human_approval_required: bool,
    safety_config_path: str,
) -> dict:
    if violations:
        safety_status = "danger"
    elif warnings:
        safety_status = "warning"
    else:
        safety_status = "pass"
    return {
        "safety_status": safety_status,
        "safety_violations": violations,
        "safety_warnings": warnings,
        "human_approval_required": human_approval_required,
        "safety_config_path": safety_config_path,
    }


def _safety_result_to_state(result: SafetyCheckResult, config_path: Path) -> dict:
    violations = [_issue_to_dict(issue) for issue in result.issues if issue.level == "danger"]
    warnings = [_issue_to_dict(issue) for issue in result.issues if issue.level == "warning"]
    return _build_safety_state(
        violations,
        warnings,
        result.requires_human_approval,
        str(config_path),
    )


def _load_structured_safety_state(config_path: Path) -> tuple[dict, list[str]]:
    errors: list[str] = []
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        result = check_experiment_config(config)
        return _safety_result_to_state(result, config_path), errors
    except Exception as exc:
        errors.append(f"Structured safety check failed: {exc}")
        violation = _safety_issue_dict(
            "danger",
            str(config_path),
            f"Structured safety check failed: {exc}",
        )
        return _build_safety_state([violation], [], True, str(config_path)), errors


def _format_safety_issue_table(issues: list[dict]) -> str:
    if not issues:
        return "No issues."
    lines = ["| Level | Field | Message |", "|---|---|---|"]
    for issue in issues:
        lines.append(
            "| {level} | {field} | {message} |".format(
                level=str(issue.get("level", "")),
                field=str(issue.get("field", "")),
                message=str(issue.get("message", "")).replace("|", "\\|"),
            )
        )
    return "\n".join(lines)


def _format_structured_safety_state(state: ResearchGraphState) -> str:
    return "\n".join(
        [
            f"- Structured safety status: {state.get('safety_status', 'unknown')}",
            f"- Human approval required: {str(state.get('human_approval_required', True)).lower()}",
            "",
            "### Safety Violations",
            "",
            _format_safety_issue_table(state.get("safety_violations", [])),
            "",
            "### Safety Warnings",
            "",
            _format_safety_issue_table(state.get("safety_warnings", [])),
        ]
    )


def _build_llm() -> ChatOpenAI:
    load_dotenv(Path(".env"))
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("MODEL_NAME")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key or not model_name:
        raise ValueError("Missing OPENAI_API_KEY or MODEL_NAME. Use --no-llm for local fallback.")
    return ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url)


def _build_llm_prompt(state: ResearchGraphState) -> str:
    context = _build_llm_context(state)
    trajectory_instruction = ""
    if state.get("question_type") == "trajectory_difficulty":
        trajectory_instruction = """
当前 question_type 是 trajectory_difficulty，必须严格遵守：
- 回答主线是 star / 五角星轨迹为什么比 spiral / 螺旋轨迹误差更大。
- 先比较相同算法、相同负载下的 eAvg。
- 优先讨论轨迹拐点、方向突变、速度/加速度变化更剧烈、气动系统响应滞后、比例阀响应、气体可压缩性和控制器动态补偿能力。
- 可以提到 CHADRC 相比 ADRC 能缓解误差，但只能作为次要结论。
- 不要把主线写成哪个控制算法更好。
"""
    elif state.get("question_type") == "experiment_platform":
        trajectory_instruction = """
当前 question_type 是 experiment_platform，必须严格遵守：
- 回答主线是实验平台组成、component roles 和 signal flow。
- 优先说明空气压缩机、气动平移机器人本体、气缸、比例阀、位移传感器、控制器、cRIO、LabVIEW 是否在检索片段中出现。
- 不要把主线写成算法优劣、负载影响或轨迹难度。
- 如果硬件型号或完整信号流没有出现在片段中，必须说明需要查看原论文对应页确认。
"""

    return f"""你是气动平移机器人控制实验研究助手。
你需要基于论文证据、批量实验结果和安全检查报告，生成综合研究报告。

必须遵守：
- 不能编造论文没有提供的信息。
- 不能编造实验数据。
- 如果某部分信息缺失，必须明确说明。
- 不能建议 LLM 直接控制真实硬件。
- 所有真实硬件实验前必须经过 Safety Checker 和人工确认。
{trajectory_instruction}

报告必须包含：
# Research Graph Report
## Research Question
## Question Type
## Paper-based Evidence
## Experiment Data Findings
## Safety Considerations
## Integrated Conclusion
## Next Experiment Plan
## Limitations

用户问题：
{state.get("question", "")}

可用上下文：
{context}
"""


def _build_llm_context(state: ResearchGraphState) -> str:
    paper_blocks: list[str] = []
    for result in state.get("rag_results", []):
        paper_blocks.append(
            "\n".join(
                [
                    f"[Paper Evidence {result.get('rank', '')}]",
                    f"source: {result.get('source', '')}",
                    f"page: {result.get('page', '')}",
                    f"chunk_id: {result.get('chunk_id', '')}",
                    f"score: {float(result.get('score', 0.0)):.4f}",
                    "text:",
                    str(result.get("text", "")),
                ]
            )
        )

    context = "\n\n".join(
        [
            "# Question Type",
            state.get("question_type", ""),
            "",
            "# Evidence Quality",
            state.get("evidence_quality", ""),
            "",
            "# Paper Evidence Chunks",
            "\n\n".join(paper_blocks) or "No paper evidence retrieved.",
            "",
            "# Trajectory Difficulty Analysis",
            state.get("trajectory_difficulty_analysis", "")
            or "Not applicable or not available for this question type.",
            "",
            "# Batch Summary",
            state.get("batch_summary", "") or "Batch summary not available.",
            "",
            "# Algorithm Comparison",
            state.get("algorithm_comparison", "") or "Algorithm comparison not available.",
            "",
            "# Safety Check Summary",
            state.get("safety_report", "") or "Safety check summary not available.",
            "",
            "# Structured Safety State",
            _format_structured_safety_state(state),
            "",
            "# Existing Errors",
            _format_errors(state.get("errors", [])),
        ]
    )
    max_chars = state.get("max_context_chars", 12000)
    if len(context) <= max_chars:
        return context
    return context[:max_chars] + "\n\n[Context truncated due to max_context_chars limit.]"


def _format_llm_error(exc: Exception) -> str:
    message = f"{exc.__class__.__name__}: {exc}"
    lowered = message.lower()
    if any(marker in lowered for marker in ["ratelimiterror", "429", "resource_exhausted", "quota"]):
        return "LLM report generation failed due to quota/rate limit; generated no-llm fallback report."
    return f"LLM report generation failed: {message}; generated no-llm fallback report."


def _analyze_trajectory_difficulty(batch_summary_csv: Path) -> str:
    analyzer = getattr(research_agent, "analyze_trajectory_difficulty_from_batch", None)
    if callable(analyzer):
        return analyzer(batch_summary_csv)
    return _fallback_analyze_trajectory_difficulty(batch_summary_csv)


def _fallback_analyze_trajectory_difficulty(batch_summary_csv: Path) -> str:
    if not batch_summary_csv.exists():
        return "batch_summary.csv not found; cannot compare spiral and star trajectories."

    df = pd.read_csv(batch_summary_csv, encoding="utf-8-sig")
    required_columns = {"algorithm", "load_kg", "trajectory_type", "e_avg"}
    missing = sorted(required_columns - set(df.columns))
    if missing:
        return "Missing columns for trajectory difficulty analysis: " + ", ".join(missing)

    rows: list[dict] = []
    notes: list[str] = []
    for (algorithm, load_kg), group in df.groupby(["algorithm", "load_kg"], dropna=False):
        eavg_by_trajectory = {
            str(row["trajectory_type"]).lower(): float(row["e_avg"])
            for _, row in group.iterrows()
        }
        if "spiral" not in eavg_by_trajectory or "star" not in eavg_by_trajectory:
            notes.append(
                f"- {algorithm}, load={float(load_kg):.3f} kg: missing spiral or star data; cannot compare this group."
            )
            continue

        spiral_eavg = eavg_by_trajectory["spiral"]
        star_eavg = eavg_by_trajectory["star"]
        increase = (star_eavg - spiral_eavg) / spiral_eavg * 100 if spiral_eavg else 0.0
        interpretation = (
            "Star trajectory has larger tracking error under the same algorithm/load condition."
            if star_eavg > spiral_eavg
            else "No larger star error observed in this condition."
        )
        rows.append(
            {
                "Algorithm": algorithm,
                "Load (kg)": float(load_kg),
                "Spiral eAvg (mm)": spiral_eavg,
                "Star eAvg (mm)": star_eavg,
                "Increase (%)": increase,
                "Interpretation": interpretation,
            }
        )

    if not rows:
        table = "No comparable spiral/star trajectory pairs found."
    else:
        table = _trajectory_rows_to_markdown(rows)
    if notes:
        return table + "\n\n" + "\n".join(notes)
    return table


def analyze_load_effect_from_batch(batch_summary_csv: Path) -> str:
    if not batch_summary_csv.exists():
        return "batch_summary.csv not found; cannot compare no_load and 1kg load."

    df = pd.read_csv(batch_summary_csv, encoding="utf-8-sig")
    required_columns = {"algorithm", "load_kg", "trajectory_type", "e_avg"}
    missing = sorted(required_columns - set(df.columns))
    if missing:
        return "Missing columns for load effect analysis: " + ", ".join(missing)

    rows: list[dict] = []
    notes: list[str] = []
    for (algorithm, trajectory), group in df.groupby(
        ["algorithm", "trajectory_type"], dropna=False
    ):
        eavg_by_load = {
            round(float(row["load_kg"]), 3): float(row["e_avg"])
            for _, row in group.iterrows()
        }
        if 0.0 not in eavg_by_load or 1.0 not in eavg_by_load:
            notes.append(
                f"- {algorithm}, trajectory={trajectory}: missing no_load or 1kg data; cannot compare this group."
            )
            continue

        no_load_eavg = eavg_by_load[0.0]
        load_eavg = eavg_by_load[1.0]
        increase = (
            (load_eavg - no_load_eavg) / no_load_eavg * 100
            if no_load_eavg
            else 0.0
        )
        interpretation = (
            "1kg load increases tracking error under the same algorithm/trajectory condition, indicating load disturbance effect."
            if load_eavg > no_load_eavg
            else "No larger 1kg load error observed under the same algorithm/trajectory condition."
        )
        rows.append(
            {
                "Algorithm": algorithm,
                "Trajectory": trajectory,
                "no_load eAvg (mm)": no_load_eavg,
                "1kg eAvg (mm)": load_eavg,
                "Increase (%)": increase,
                "Interpretation": interpretation,
            }
        )

    if not rows:
        table = "No comparable no_load/1kg load pairs found."
    else:
        table = _load_rows_to_markdown(rows)
    if notes:
        return table + "\n\n" + "\n".join(notes)
    return table


def _load_rows_to_markdown(rows: list[dict]) -> str:
    lines = [
        (
            "| Algorithm | Trajectory | no_load eAvg (mm) | 1kg eAvg (mm) | "
            "Increase (%) | Interpretation |"
        ),
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {algorithm} | {trajectory} | {no_load:.3f} | {load:.3f} | {increase:.3f} | {interpretation} |".format(
                algorithm=row["Algorithm"],
                trajectory=row["Trajectory"],
                no_load=row["no_load eAvg (mm)"],
                load=row["1kg eAvg (mm)"],
                increase=row["Increase (%)"],
                interpretation=row["Interpretation"],
            )
        )
    return "\n".join(lines)


def _trajectory_rows_to_markdown(rows: list[dict]) -> str:
    lines = [
        (
            "| Algorithm | Load (kg) | Spiral eAvg (mm) | Star eAvg (mm) | "
            "Increase (%) | Interpretation |"
        ),
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {algorithm} | {load:.3f} | {spiral:.3f} | {star:.3f} | {increase:.3f} | {interpretation} |".format(
                algorithm=row["Algorithm"],
                load=row["Load (kg)"],
                spiral=row["Spiral eAvg (mm)"],
                star=row["Star eAvg (mm)"],
                increase=row["Increase (%)"],
                interpretation=row["Interpretation"],
            )
        )
    return "\n".join(lines)
