from __future__ import annotations

from pathlib import Path

import scripts.app_streamlit as app_streamlit


def test_demo_copy_states_research_assistant_safety_boundary() -> None:
    assert app_streamlit.APP_TITLE == "气动平移机器人实验研究辅助 Agent"
    assert "仅用于研究辅助和离线分析" in app_streamlit.SAFETY_BOUNDARY_TEXT
    assert "不直接控制真实硬件" in app_streamlit.SAFETY_BOUNDARY_TEXT
    assert "安全检查和人工确认" in app_streamlit.SAFETY_BOUNDARY_TEXT


def test_overview_architecture_matches_current_implementation() -> None:
    architecture = app_streamlit.ARCHITECTURE_TEXT
    expected_terms = [
        "用户问题",
        "任务分类",
        "Paper RAG",
        "Experiment Analysis",
        "Safety Checker",
        "证据与安全判断",
        "LangGraph Research Agent",
        "可追溯研究报告",
    ]
    for term in expected_terms:
        assert term in architecture


def test_rl_copy_is_design_only_without_training_button() -> None:
    assert app_streamlit.RL_DESIGN_ONLY_TEXT == (
        "RL 参数优化：后续设计，当前尚未实现训练与自动调参闭环。"
    )
    source = Path(app_streamlit.__file__).read_text(encoding="utf-8")
    assert "Run RL" not in source
    assert "开始训练" not in source


def test_safety_danger_copy_and_detector() -> None:
    assert app_streamlit.SAFETY_STOP_TEXT == "流程已阻断，需要修正危险项并人工确认。"
    assert app_streamlit.report_mentions_danger("## Issues\n- danger: pressure high")
    assert app_streamlit.report_mentions_danger("## Issues\n- 危险：压力过高")
    assert not app_streamlit.report_mentions_danger("No safety issues found.")


def test_paper_rag_page_keeps_metadata_formatter() -> None:
    source = Path(app_streamlit.__file__).read_text(encoding="utf-8")
    assert "format_retrieval_results(results" in source
    assert "source, page, chunk_id, and score" in source


def test_sanitize_message_hides_project_root_and_traceback_lines() -> None:
    message = (
        "Traceback (most recent call last):\n"
        f'  File "{app_streamlit.PROJECT_ROOT / "scripts" / "app_streamlit.py"}", line 1\n'
        f"error in {app_streamlit.PROJECT_ROOT}"
    )
    sanitized = app_streamlit.sanitize_message(message)
    assert str(app_streamlit.PROJECT_ROOT) not in sanitized
    assert "Traceback" not in sanitized
    assert 'File "' not in sanitized
    assert "<project-root>" in sanitized
