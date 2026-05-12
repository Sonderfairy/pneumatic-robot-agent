from pathlib import Path

from autolab_agent.research_agent import (
    build_research_context,
    build_research_prompt,
    read_text_if_exists,
)


def sample_rag_results() -> list[dict]:
    return [
        {
            "rank": 1,
            "source": "robot_thesis.pdf",
            "page": 12,
            "chunk_id": "robot_thesis_p12_c0",
            "score": 0.1234,
            "text": "CHADRC 用于气动平移机器人轨迹跟踪实验。",
        }
    ]


def test_build_research_context_contains_question() -> None:
    context = build_research_context(
        question="CHADRC 是否优于 ADRC？",
        rag_results=sample_rag_results(),
        batch_summary="batch summary",
        algorithm_comparison="algorithm comparison",
        safety_report="safety report",
    )

    assert "CHADRC 是否优于 ADRC？" in context


def test_build_research_context_contains_chunk_metadata() -> None:
    context = build_research_context(
        question="test",
        rag_results=sample_rag_results(),
        batch_summary="batch summary",
        algorithm_comparison="algorithm comparison",
        safety_report="safety report",
    )

    assert "source: robot_thesis.pdf" in context
    assert "page: 12" in context
    assert "chunk_id: robot_thesis_p12_c0" in context


def test_build_research_prompt_contains_report_title() -> None:
    prompt = build_research_prompt("test question", "test context")

    assert "Research Assistant Report" in prompt


def test_build_research_prompt_contains_safety_requirements() -> None:
    prompt = build_research_prompt("test question", "test context")

    assert "Safety Checker" in prompt
    assert "人工确认" in prompt


def test_read_text_if_exists_missing_file(tmp_path: Path) -> None:
    assert read_text_if_exists(tmp_path / "missing.md") == ""
