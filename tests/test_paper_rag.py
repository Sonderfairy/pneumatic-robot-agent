from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pytest
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.paper_rag import (
    INDEX_METADATA_FILENAME,
    RagIndexVersionError,
    build_tfidf_index,
    clean_extracted_text,
    expand_query,
    extract_markdown_chunks,
    extract_pdf_chunks,
    format_retrieval_results,
    load_index_metadata,
    load_tfidf_index,
    retrieve,
    save_chunks,
    split_text,
)


def write_sample_md(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# Sample RAG Notes",
                "气动平移机器人实验平台包含比例阀、位移传感器和气缸。",
                "ADRC 控制算法用于提升轨迹跟踪能力。",
                "CHADRC 控制算法进一步处理耦合扰动和气动延迟。",
                "RMSE 可以评价轨迹误差，Safety Checker 用于实验配置审查。",
                "批量实验分析可以比较不同轨迹和负载条件。",
            ]
        ),
        encoding="utf-8",
    )


def test_split_text_overlap() -> None:
    text = "气动平移机器人" * 120

    chunks = split_text(text, chunk_size=80, chunk_overlap=20)

    assert len(chunks) > 1
    assert chunks[0][-20:] == chunks[1][:20]


def test_extract_markdown_chunks(tmp_path) -> None:
    md_path = tmp_path / "sample.md"
    write_sample_md(md_path)

    chunks = extract_markdown_chunks(md_path, chunk_size=80, chunk_overlap=20)

    assert chunks
    assert chunks[0].source == "sample.md"
    assert chunks[0].page == 1


def test_build_and_load_tfidf_index(tmp_path) -> None:
    md_path = tmp_path / "sample.md"
    index_dir = tmp_path / "index"
    write_sample_md(md_path)
    chunks = extract_markdown_chunks(md_path, chunk_size=80, chunk_overlap=20)

    build_tfidf_index(chunks, index_dir)
    loaded_chunks, vectorizer, matrix = load_tfidf_index(index_dir)

    assert (index_dir / "chunks.jsonl").exists()
    assert (index_dir / "tfidf_vectorizer.joblib").exists()
    assert (index_dir / "tfidf_matrix.npz").exists()
    assert (index_dir / INDEX_METADATA_FILENAME).exists()
    assert len(loaded_chunks) == len(chunks)
    assert vectorizer is not None
    assert matrix.shape[0] == len(chunks)


def test_index_metadata_is_saved_with_versions_and_sources(tmp_path) -> None:
    md_path = tmp_path / "sample.md"
    index_dir = tmp_path / "index"
    write_sample_md(md_path)
    chunks = extract_markdown_chunks(md_path, chunk_size=80, chunk_overlap=20)

    build_tfidf_index(chunks, index_dir)

    metadata = load_index_metadata(index_dir / INDEX_METADATA_FILENAME)
    assert metadata["index_schema_version"] == "1"
    assert metadata["sklearn_version"] == sklearn.__version__
    assert metadata["python_version"]
    assert metadata["chunk_count"] == len(chunks)
    assert metadata["vectorizer"]["analyzer"] == "char_wb"
    assert metadata["vectorizer"]["ngram_range"] == [2, 5]
    assert metadata["sources"] == [
        {
            "source": "sample.md",
            "chunk_count": len(chunks),
            "pages": [1],
        }
    ]
    assert metadata["created_at"]


def test_metadata_version_mismatch_fails_before_joblib_load(
    tmp_path, monkeypatch
) -> None:
    md_path = tmp_path / "sample.md"
    index_dir = tmp_path / "index"
    write_sample_md(md_path)
    chunks = extract_markdown_chunks(md_path, chunk_size=80, chunk_overlap=20)
    build_tfidf_index(chunks, index_dir)
    metadata_path = index_dir / INDEX_METADATA_FILENAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["sklearn_version"] = "0.0.0"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    def fail_if_called(_path):
        raise AssertionError("joblib.load should not run for incompatible metadata")

    monkeypatch.setattr("autolab_agent.paper_rag.joblib.load", fail_if_called)

    with pytest.raises(RagIndexVersionError, match="sklearn version.*incompatible"):
        load_tfidf_index(index_dir)


def test_legacy_index_without_metadata_fails_before_joblib_load(
    tmp_path, monkeypatch
) -> None:
    md_path = tmp_path / "sample.md"
    index_dir = tmp_path / "legacy_index"
    write_sample_md(md_path)
    chunks = extract_markdown_chunks(md_path, chunk_size=80, chunk_overlap=20)
    index_dir.mkdir()
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        max_features=80000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform([chunk.text for chunk in chunks])
    save_chunks(chunks, index_dir / "chunks.jsonl")
    joblib.dump(vectorizer, index_dir / "tfidf_vectorizer.joblib")
    sparse.save_npz(index_dir / "tfidf_matrix.npz", matrix)

    def fail_if_called(_path):
        raise AssertionError("joblib.load should not run for legacy metadata")

    monkeypatch.setattr("autolab_agent.paper_rag.joblib.load", fail_if_called)

    with pytest.raises(RagIndexVersionError, match="legacy index without metadata"):
        load_tfidf_index(index_dir)


def test_extract_pdf_chunks_has_source_page_and_stable_chunk_id(tmp_path) -> None:
    import fitz

    pdf_path = tmp_path / "sample_paper.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "CHADRC paper text for PDF extraction test.")
    document.save(pdf_path)
    document.close()

    chunks = extract_pdf_chunks(pdf_path, chunk_size=80, chunk_overlap=10)
    chunks_again = extract_pdf_chunks(pdf_path, chunk_size=80, chunk_overlap=10)

    assert chunks
    assert chunks[0].source == "sample_paper.pdf"
    assert chunks[0].page == 1
    assert chunks[0].chunk_id == "sample_paper_p1_c0"
    assert chunks_again[0].chunk_id == chunks[0].chunk_id


def test_retrieve_chadrc(tmp_path) -> None:
    md_path = tmp_path / "sample.md"
    index_dir = tmp_path / "index"
    write_sample_md(md_path)
    chunks = extract_markdown_chunks(md_path, chunk_size=80, chunk_overlap=20)
    build_tfidf_index(chunks, index_dir)

    results = retrieve("CHADRC 控制算法", index_dir, top_k=3)

    assert any("CHADRC" in result["text"] for result in results)


def test_retrieve_sensor(tmp_path) -> None:
    md_path = tmp_path / "sample.md"
    index_dir = tmp_path / "index"
    write_sample_md(md_path)
    chunks = extract_markdown_chunks(md_path, chunk_size=80, chunk_overlap=20)
    build_tfidf_index(chunks, index_dir)

    results = retrieve("比例阀 位移传感器", index_dir, top_k=3)

    assert any(
        "比例阀" in result["text"] or "位移传感器" in result["text"]
        for result in results
    )


def test_clean_extracted_text_and_expand_query() -> None:
    cleaned = clean_extracted_text("  气动平移机器人 \n\n\n  CHADRC\t控制  ")

    assert cleaned == "气动平移机器人\nCHADRC 控制"
    assert "复合分层自抗扰控制" in expand_query("CHADRC 控制方法")


def test_format_retrieval_results_limits_preview() -> None:
    output = format_retrieval_results(
        [
            {
                "rank": 1,
                "source": "sample.md",
                "page": 1,
                "chunk_id": "sample_p1_c0",
                "score": 0.123456,
                "text": "气动平移机器人" * 100,
            }
        ],
        max_chars=20,
    )

    assert "[1] source=sample.md | page=1 | score=0.1235" in output
    assert "chunk_id=sample_p1_c0" in output
    assert "..." in output
