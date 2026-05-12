from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.rag_answerer import (
    build_rag_context,
    build_rag_prompt,
    load_cached_answer,
    make_cache_key,
    save_cached_answer,
)


def sample_results() -> list[dict]:
    return [
        {
            "rank": 1,
            "chunk_id": "paper_p1_c0",
            "source": "paper.pdf",
            "page": 1,
            "score": 0.42,
            "text": "CHADRC 使用扩张状态观测器和扰动补偿。",
        },
        {
            "rank": 2,
            "chunk_id": "paper_p2_c0",
            "source": "paper.pdf",
            "page": 2,
            "score": 0.31,
            "text": "气动平移机器人存在气体可压缩性和多轴耦合。",
        },
    ]


def test_build_rag_context_keeps_citation_metadata() -> None:
    context = build_rag_context(sample_results())

    assert "source: paper.pdf" in context
    assert "page: 1" in context
    assert "chunk_id: paper_p1_c0" in context


def test_build_rag_context_limits_total_chars() -> None:
    results = sample_results()
    results[0]["text"] = "A" * 1000

    context = build_rag_context(results, max_total_chars=260)

    assert len(context) <= 270
    assert "source: paper.pdf" in context


def test_build_rag_prompt_contains_constraints_and_sections() -> None:
    prompt = build_rag_prompt("CHADRC 解决了什么问题？", "context")

    assert "只能基于给定的论文片段回答问题" in prompt
    assert "# Answer" in prompt
    assert "# Evidence" in prompt
    assert "# Limitations" in prompt
    assert "# Retrieved Chunks" in prompt


def test_make_cache_key_is_stable_for_same_input() -> None:
    first = make_cache_key("问题", sample_results(), "gemini-2.5-flash")
    second = make_cache_key("问题", sample_results(), "gemini-2.5-flash")

    assert first == second
    assert len(first) == 64


def test_make_cache_key_changes_for_different_question() -> None:
    first = make_cache_key("问题 A", sample_results(), "gemini-2.5-flash")
    second = make_cache_key("问题 B", sample_results(), "gemini-2.5-flash")

    assert first != second


def test_cached_answer_round_trip_uses_markdown_file(tmp_path) -> None:
    cache_key = make_cache_key("问题", sample_results(), "gemini-2.5-flash")

    save_cached_answer(tmp_path, cache_key, "# Answer\n\n缓存回答")
    loaded = load_cached_answer(tmp_path, cache_key)

    assert loaded == "# Answer\n\n缓存回答"
    assert (tmp_path / f"{cache_key}.md").exists()
