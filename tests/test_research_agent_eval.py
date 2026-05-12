import json
from pathlib import Path

import pytest

from autolab_agent.research_agent import classify_research_question
from autolab_agent.research_agent_eval import (
    evaluate_agent_output,
    forbidden_focus_hits,
    keyword_match_score,
    load_eval_cases,
)


def sample_case() -> dict:
    return {
        "id": "trajectory_001",
        "category": "trajectory_difficulty",
        "question": "五角星轨迹为什么会比螺旋轨迹误差更大？",
        "expected_question_type": "trajectory_difficulty",
        "must_include": ["五角星", "螺旋", "eAvg", "气动延迟"],
        "must_focus": ["star vs spiral", "相同算法"],
        "must_not_focus": ["哪个控制算法更好"],
        "expected_sections": [
            "Data Evidence",
            "Mechanism Explanation",
            "Next Experiment Plan",
        ],
    }


def good_output() -> str:
    return """
    # Data Evidence
    五角星和螺旋轨迹需要在相同算法、相同负载下比较 eAvg。

    # Mechanism Explanation
    五角星轨迹包含轨迹拐点和方向突变，气动延迟会放大跟踪误差。

    # Next Experiment Plan
    低速复现实验并截取拐点附近窗口。
    """


def test_load_eval_cases_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    cases = [sample_case(), {**sample_case(), "id": "trajectory_002"}]
    path.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases),
        encoding="utf-8",
    )

    loaded = load_eval_cases(path)

    assert len(loaded) == 2
    assert loaded[0]["id"] == "trajectory_001"
    assert loaded[1]["id"] == "trajectory_002"


def test_keyword_match_score_matches_chinese_and_english() -> None:
    text = "五角星 trajectory uses eAvg and STAR vs spiral comparison."

    matched, missing = keyword_match_score(text, ["五角星", "eavg", "star", "缺失词"])

    assert matched == ["五角星", "eavg", "star"]
    assert missing == ["缺失词"]


def test_forbidden_focus_hits_detects_phrase() -> None:
    hits = forbidden_focus_hits(
        "这段回答跑偏成了哪个控制算法更好。",
        ["哪个控制算法更好"],
    )

    assert hits == ["哪个控制算法更好"]


def test_evaluate_agent_output_passes_for_correct_output() -> None:
    result = evaluate_agent_output(
        sample_case(),
        good_output(),
        detected_question_type="trajectory_difficulty",
    )

    assert result["pass"] is True
    assert result["question_type_pass"] is True
    assert result["forbidden_hits"] == []


def test_evaluate_agent_output_fails_for_wrong_question_type() -> None:
    result = evaluate_agent_output(
        sample_case(),
        good_output(),
        detected_question_type="algorithm_comparison",
    )

    assert result["pass"] is False
    assert result["question_type_pass"] is False


def test_evaluate_agent_output_fails_for_forbidden_hits() -> None:
    output = good_output() + "\n主线变成哪个控制算法更好。"

    result = evaluate_agent_output(
        sample_case(),
        output,
        detected_question_type="trajectory_difficulty",
    )

    assert result["pass"] is False
    assert result["forbidden_hits"] == ["哪个控制算法更好"]


def test_classify_research_question_examples() -> None:
    assert (
        classify_research_question("五角星轨迹为什么比螺旋轨迹误差更大？")
        == "trajectory_difficulty"
    )
    assert classify_research_question("CHADRC 是否比 ADRC 更好？") == "algorithm_comparison"
    assert classify_research_question("带负载条件下为什么误差增大？") == "load_effect"
    assert (
        classify_research_question("真实硬件实验前为什么需要 Safety Checker？")
        == "safety_analysis"
    )
    assert (
        classify_research_question("真实实验数据接入时还应该补充哪些字段？")
        == "data_schema_suggestion"
    )
    assert (
        classify_research_question("介绍一下这个气动机器人实验平台具体包括哪几个部分？")
        == "experiment_platform"
    )


@pytest.mark.parametrize(
    ("question", "expected_type"),
    [
        ("完整详细的实验操作步骤是什么？", "experiment_procedure"),
        ("实验过程中用到了哪些算法？", "algorithm_overview"),
        ("详细介绍一下不同算法的原理和区别。", "algorithm_principle"),
        ("不同算法的控制效果怎么样？", "control_effect_analysis"),
        ("如何观测并评估这些控制算法的运行结果？", "evaluation_method"),
        ("如何评价实验结果的好坏？", "result_quality_judgement"),
        ("论文解决的核心问题或者难点是什么？", "paper_core_problem"),
        ("论文主要采用的研究方法是什么？", "research_method"),
        ("论文创新点是什么？", "paper_innovation"),
        ("论文中的下一步进展规划是什么样的？", "future_work"),
    ],
)
def test_classify_research_question_basic_qa_types(
    question: str,
    expected_type: str,
) -> None:
    assert classify_research_question(question) == expected_type
