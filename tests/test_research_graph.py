from pathlib import Path

import pytest

from autolab_agent.research_graph import (
    build_research_graph,
    check_prerequisites_node,
    classify_question_node,
    generate_report_node,
    save_report_node,
)
from autolab_agent.research_agent_eval import evaluate_agent_output


def test_build_research_graph_can_compile() -> None:
    graph = build_research_graph()

    assert graph is not None
    assert hasattr(graph, "invoke")


def test_classify_question_node_detects_trajectory_difficulty() -> None:
    state = {
        "question": "五角星轨迹为什么比螺旋轨迹误差更大？",
        "errors": [],
    }

    result = classify_question_node(state)

    assert result["question_type"] == "trajectory_difficulty"


def test_generate_report_node_no_llm_contains_report_title() -> None:
    state = {
        "question": "测试问题",
        "question_type": "general_research",
        "no_llm": True,
        "rag_results": [],
        "batch_summary": "batch summary",
        "algorithm_comparison": "algorithm comparison",
        "trajectory_difficulty_analysis": "",
        "safety_report": "safety report",
        "evidence_quality": "sufficient_for_draft",
        "errors": [],
    }

    result = generate_report_node(state)

    assert "Research Graph Report" in result["final_report"]
    assert "## Research Question" in result["final_report"]
    assert result["errors"] == []


def base_report_state(question_type: str) -> dict:
    return {
        "question": "测试问题",
        "question_type": question_type,
        "no_llm": True,
        "rag_results": [],
        "batch_summary": "batch summary with eAvg, CHADRC, ADRC, spiral, star, load",
        "algorithm_comparison": "Algorithm Comparison with Improvement and Better Algorithm",
        "trajectory_difficulty_analysis": "star vs spiral eAvg comparison under 相同算法 and 相同负载",
        "load_effect_analysis": "no_load vs 1kg eAvg comparison with load disturbance",
        "safety_report": "Safe: true; Requires human approval: true",
        "evidence_quality": "sufficient_for_draft",
        "errors": [],
    }


def test_trajectory_difficulty_report_has_task_sections() -> None:
    result = generate_report_node(base_report_state("trajectory_difficulty"))
    report = result["final_report"]

    assert "## Data Evidence" in report
    assert "## Mechanism Explanation" in report
    assert "## Next Experiment Plan" in report
    assert "轨迹拐点" in report
    assert "气动延迟" in report


def test_algorithm_comparison_report_has_required_sections() -> None:
    result = generate_report_node(base_report_state("algorithm_comparison"))
    report = result["final_report"]

    assert "## Paper-based Evidence" in report
    assert "## Experiment Data Findings" in report
    assert "## Integrated Conclusion" in report
    assert "ADRC vs CHADRC" in report


def test_load_effect_report_mentions_disturbance() -> None:
    result = generate_report_node(base_report_state("load_effect"))
    report = result["final_report"]

    assert "## Data Evidence" in report
    assert "## Mechanism Explanation" in report
    assert "扰动" in report
    assert "1kg" in report


def test_safety_analysis_report_mentions_constraints() -> None:
    result = generate_report_node(base_report_state("safety_analysis"))
    report = result["final_report"]

    assert "## Safety Considerations" in report
    assert "气源压力" in report
    assert "比例阀电压" in report
    assert "气缸行程" in report
    assert "人工确认" in report


def test_data_schema_report_mentions_recommended_fields() -> None:
    result = generate_report_node(base_report_state("data_schema_suggestion"))
    report = result["final_report"]

    assert "## Recommended Fields" in report
    assert "气源压力" in report
    assert "比例阀电压" in report
    assert "控制量" in report
    assert "采样时间" in report


def test_experiment_platform_report_mentions_components_and_flow() -> None:
    result = generate_report_node(base_report_state("experiment_platform"))
    report = result["final_report"]

    assert "## Platform Components" in report
    assert "## Component Roles" in report
    assert "## Signal Flow" in report
    assert "比例阀" in report
    assert "位移传感器" in report
    assert "控制器" in report


def test_experiment_platform_report_passes_eval_case() -> None:
    case = {
        "id": "platform_001",
        "category": "experiment_platform",
        "question": "介绍一下这个气动机器人实验平台具体包括哪几个部分？",
        "expected_question_type": "experiment_platform",
        "must_include": ["实验平台", "空气压缩机", "比例阀", "位移传感器", "控制器", "气动平移机器人"],
        "must_not_focus": ["只讨论 CHADRC 是否优于 ADRC", "只讨论五角星轨迹误差"],
        "expected_sections": [
            "Platform Components",
            "Component Roles",
            "Signal Flow",
            "Paper Evidence",
            "Limitations",
        ],
    }
    output = generate_report_node(base_report_state("experiment_platform"))["final_report"]

    result = evaluate_agent_output(
        case,
        output,
        detected_question_type="experiment_platform",
    )

    assert result["pass"] is True


@pytest.mark.parametrize(
    ("question_type", "expected_sections"),
    [
        (
            "experiment_procedure",
            ["## Procedure", "## Safety Check", "## Data Collection", "## Offline Analysis"],
        ),
        (
            "algorithm_overview",
            ["## Algorithms Used", "## Experiment Role", "## Comparison Setup"],
        ),
        (
            "algorithm_principle",
            ["## Algorithm Principles", "## ADRC Principle", "## CHADRC Principle", "## Differences"],
        ),
        (
            "control_effect_analysis",
            ["## Data Evidence", "## Control Effect Analysis", "## Algorithm Performance", "## Comparison Summary"],
        ),
        (
            "evaluation_method",
            ["## Observed Signals", "## Evaluation Metrics", "## Analysis Workflow"],
        ),
        (
            "result_quality_judgement",
            ["## Quality Criteria", "## Data Evidence", "## Bad Result Warning Signs", "## Metrics to Check"],
        ),
        (
            "paper_core_problem",
            ["## Core Problem", "## Technical Challenges", "## Why It Matters", "## Paper Evidence"],
        ),
        (
            "research_method",
            ["## Research Method", "## Workflow", "## Validation"],
        ),
        (
            "paper_innovation",
            ["## Innovation Points", "## Evidence From Paper", "## Connection to Current Agent Project"],
        ),
        (
            "future_work",
            ["## Future Work", "## Next Experiment Plan", "## Engineering Extensions"],
        ),
    ],
)
def test_basic_qa_local_reports_have_expected_sections(
    question_type: str,
    expected_sections: list[str],
) -> None:
    report = generate_report_node(base_report_state(question_type))["final_report"]

    for section in expected_sections:
        assert section in report


def test_save_report_node_writes_tmp_path_report(tmp_path: Path) -> None:
    output_path = tmp_path / "research_graph_report.md"
    state = {
        "final_report": "# Research Graph Report\n\nhello",
        "output_path": str(output_path),
    }

    result = save_report_node(state)

    assert result["output_path"] == str(output_path)
    assert output_path.exists()
    assert "Research Graph Report" in output_path.read_text(encoding="utf-8-sig")


def test_check_prerequisites_node_records_missing_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    state = {
        "question": "测试问题",
        "top_k": 6,
        "max_context_chars": 12000,
        "no_llm": True,
        "errors": [],
        "output_path": "reports/research_graph_report.md",
    }

    result = check_prerequisites_node(state)

    assert "errors" in result
    assert result["errors"]
    assert any("Missing prerequisite" in error for error in result["errors"])
