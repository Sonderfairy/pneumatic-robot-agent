import json
from pathlib import Path

import pytest

import autolab_agent.research_graph as research_graph
from autolab_agent.research_graph import (
    build_research_graph,
    check_prerequisites_node,
    classify_question_node,
    generate_report_node,
    save_report_node,
)
from autolab_agent.research_agent_eval import evaluate_agent_output


def valid_safety_config() -> dict:
    return {
        "experiment_name": "sample_spiral_tracking",
        "air_pressure_mpa": 0.6,
        "valve_voltage_min": 0.0,
        "valve_voltage_max": 10.0,
        "trajectory": {
            "x_min_mm": -150,
            "x_max_mm": 150,
            "y_min_mm": -150,
            "y_max_mm": 150,
            "z_min_mm": -480,
            "z_max_mm": -400,
            "max_speed_mm_s": 800,
        },
        "cylinder": {
            "stroke_min_mm": 0,
            "stroke_max_mm": 200,
        },
        "controller": {
            "algorithm": "CHADRC",
            "requires_human_approval": True,
        },
    }


def write_graph_prerequisites(
    root: Path,
    safety_config: dict | None = None,
    safety_report: str | None = "# Safety Check Report\n\n## Result\n\n- Safe: true\n- Requires human approval: true\n\n## Issues\n\nNo safety issues found.\n",
) -> None:
    (root / "data" / "rag_index").mkdir(parents=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "reports").mkdir()

    if safety_config is not None:
        (root / "data" / "sample_experiment_config.json").write_text(
            json.dumps(safety_config),
            encoding="utf-8",
        )
    if safety_report is not None:
        (root / "reports" / "safety_check_report.md").write_text(
            safety_report,
            encoding="utf-8",
        )

    (root / "reports" / "algorithm_comparison.md").write_text(
        "Algorithm Comparison with Improvement and Better Algorithm",
        encoding="utf-8",
    )
    (root / "reports" / "batch_summary.csv").write_text(
        "\n".join(
            [
                "experiment_id,algorithm,trajectory_type,load_kg,e_avg",
                "adrc_spiral_no_load,ADRC,spiral,0.0,2.0",
                "chadrc_spiral_no_load,CHADRC,spiral,0.0,1.0",
                "adrc_star_no_load,ADRC,star,0.0,3.0",
                "chadrc_star_no_load,CHADRC,star,0.0,2.0",
            ]
        ),
        encoding="utf-8",
    )


def patch_retrieve(monkeypatch) -> None:
    monkeypatch.setattr(
        research_graph,
        "retrieve",
        lambda *args, **kwargs: [
            {
                "rank": 1,
                "chunk_id": "sample_p1_c0",
                "source": "sample.md",
                "page": 1,
                "score": 1.0,
                "text": "sample paper evidence",
            }
        ],
    )


def invoke_tmp_graph(tmp_path: Path, monkeypatch, question: str = "general question") -> dict:
    monkeypatch.chdir(tmp_path)
    patch_retrieve(monkeypatch)
    graph = build_research_graph()
    return graph.invoke(
        {
            "question": question,
            "top_k": 6,
            "max_context_chars": 12000,
            "no_llm": True,
            "errors": [],
            "output_path": "reports/test_graph_report.md",
        }
    )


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


def test_safety_pass_state_keeps_normal_flow(tmp_path: Path, monkeypatch) -> None:
    write_graph_prerequisites(tmp_path, valid_safety_config())

    result = invoke_tmp_graph(tmp_path, monkeypatch)

    assert result["safety_status"] == "pass"
    assert result["safety_violations"] == []
    assert "Research Graph Report" in result["final_report"]
    assert "Safety Stop" not in result["final_report"]


def test_safety_warning_continues_and_report_shows_warning(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = valid_safety_config()
    config["trajectory"]["max_speed_mm_s"] = 1200
    write_graph_prerequisites(tmp_path, config)

    result = invoke_tmp_graph(tmp_path, monkeypatch)

    assert result["safety_status"] == "warning"
    assert result["safety_violations"] == []
    assert any(
        warning["field"] == "trajectory.max_speed_mm_s"
        for warning in result["safety_warnings"]
    )
    assert "Research Graph Report" in result["final_report"]
    assert "Structured safety status: warning" in result["final_report"]
    assert "trajectory.max_speed_mm_s" in result["final_report"]


def test_safety_danger_routes_to_safety_stop(tmp_path: Path, monkeypatch) -> None:
    config = valid_safety_config()
    config["air_pressure_mpa"] = 0.8
    write_graph_prerequisites(tmp_path, config)

    result = invoke_tmp_graph(tmp_path, monkeypatch)

    assert result["safety_status"] == "danger"
    assert "Research Graph Safety Stop Report" in result["final_report"]
    assert "## Next Experiment Plan" not in result["final_report"]
    assert "Do not execute this configuration on a real platform." in result["final_report"]


def test_safety_danger_report_contains_violations_and_human_review(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = valid_safety_config()
    config["valve_voltage_max"] = 11.0
    write_graph_prerequisites(tmp_path, config)

    result = invoke_tmp_graph(tmp_path, monkeypatch)
    report = result["final_report"]

    assert "valve_voltage_max" in report
    assert "Valve voltage maximum must be less than or equal to 10 V." in report
    assert "Human review and explicit approval are required" in report


def test_missing_safety_report_fails_closed(tmp_path: Path, monkeypatch) -> None:
    write_graph_prerequisites(
        tmp_path,
        valid_safety_config(),
        safety_report=None,
    )

    result = invoke_tmp_graph(tmp_path, monkeypatch)

    assert result["safety_status"] == "danger"
    assert any(
        violation["field"] == "reports/safety_check_report.md"
        for violation in result["safety_violations"]
    )
    assert "Research Graph Safety Stop Report" in result["final_report"]


def test_corrupt_safety_report_fails_closed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    write_graph_prerequisites(tmp_path, valid_safety_config(), safety_report="broken")
    monkeypatch.setattr(
        research_graph.research_agent,
        "load_safety_report",
        lambda path: (_ for _ in ()).throw(ValueError("corrupt safety report")),
    )

    result = invoke_tmp_graph(tmp_path, monkeypatch)

    assert result["safety_status"] == "danger"
    assert any(
        "corrupt safety report" in violation["message"]
        for violation in result["safety_violations"]
    )
    assert "Research Graph Safety Stop Report" in result["final_report"]


def test_danger_blocks_llm_generation(tmp_path: Path, monkeypatch) -> None:
    config = valid_safety_config()
    config["air_pressure_mpa"] = 0.8
    write_graph_prerequisites(tmp_path, config)
    monkeypatch.chdir(tmp_path)
    patch_retrieve(monkeypatch)
    monkeypatch.setattr(
        research_graph,
        "_build_llm",
        lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called")),
    )

    graph = build_research_graph()
    result = graph.invoke(
        {
            "question": "general question",
            "top_k": 6,
            "max_context_chars": 12000,
            "no_llm": False,
            "errors": [],
            "output_path": "reports/test_graph_report.md",
        }
    )

    assert result["safety_status"] == "danger"
    assert "Research Graph Safety Stop Report" in result["final_report"]


def test_regular_trajectory_question_unchanged_when_safety_passes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    write_graph_prerequisites(tmp_path, valid_safety_config())

    result = invoke_tmp_graph(
        tmp_path,
        monkeypatch,
        question="Why is the star trajectory harder than the spiral trajectory?",
    )

    assert result["safety_status"] == "pass"
    assert result["question_type"] == "trajectory_difficulty"
    assert "## Trajectory Difficulty" in result["final_report"]
    assert "Research Graph Safety Stop Report" not in result["final_report"]
