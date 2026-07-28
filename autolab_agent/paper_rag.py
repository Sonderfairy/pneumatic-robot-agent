from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
try:
    # Python 3.11 and later.
    from datetime import UTC, datetime
except ImportError:
    # Python 3.10 compatibility.
    from datetime import datetime, timezone

    UTC = timezone.utc

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer


INDEX_SCHEMA_VERSION = "1"
INDEX_METADATA_FILENAME = "index_metadata.json"
REBUILD_INDEX_COMMAND = r".\.venv\Scripts\python.exe scripts\build_paper_index.py"


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    page: int
    text: str


class RagIndexVersionError(RuntimeError):
    """Raised before deserialization when a Paper RAG index is not compatible."""


QUERY_EXPANSIONS = {
    "CHADRC": "复合分层自抗扰控制 复合分层 ADRC 自抗扰 控制器",
    "ADRC": "自抗扰控制 扩张状态观测器 ESO 扰动补偿",
    "CHADRC 是否比 ADRC": "高速轨迹 带1kg负载 轨迹跟踪实验 eRMS eavg 降低 更好抵抗负载影响",
    "CHADRC 的表现": "高速轨迹 带1kg负载 轨迹跟踪实验 eRMS eavg 降低 更好抵抗负载影响",
    "pneumatic translational robot": "气动平移机器人 气动并联机器人 3SPS 3CPR",
    "气动平移机器人": "pneumatic translational robot 气动并联机器人 3SPS 3CPR",
    "研究背景": "摘要 高刚度 低惯量 气体可压缩性 非线性摩擦 末端强耦合 应用价值",
    "实验平台": "控制系统实验平台 硬件组成 平台组成 空气压缩机 比例阀 位移传感器 控制器 气缸 3SPS+3CPR",
    "平台组成": "实验平台 硬件组成 空气压缩机 比例阀 位移传感器 控制器 气缸",
    "气动机器人实验平台": "气动平移机器人实验平台 控制系统实验平台 3SPS+3CPR 比例阀 位移传感器 控制器 空气压缩机",
    "硬件组成": "实验平台 平台组成 比例阀 位移传感器 控制器 气缸 空气压缩机",
    "比例阀": "proportional valve 电气比例阀 阀控气缸",
    "位移传感器": "displacement sensor 传感器 位姿测量",
    "RMSE": "均方根误差 root mean square error 轨迹误差",
    "轨迹跟踪误差": "RMSE eRMS eavg 均方根误差 末端轨迹综合误差 驱动轴综合均方根误差",
    "评价轨迹跟踪误差": "RMSE eRMS eavg 均方根误差 末端轨迹综合误差 驱动轴综合均方根误差",
    "末端误差": "末端执行器 末端综合误差 三维空间误差",
    "五角星轨迹": "星形轨迹 star trajectory 拐点 轨迹突变",
    "负载": "load 负载扰动 带负载",
    "高速轨迹": "高速 高速轨迹 速度突变 螺旋轨迹 五角星轨迹 跟踪性能",
    "带负载实验": "带1kg负载 负载 负载扰动 鲁棒性 跟踪性能",
    "Safety Checker": "气源压力 比例阀 负载 气体压缩性 扰动 安全 检查",
    "批量实验分析": "ADRC CHADRC eavg eRMS RMSE 高速轨迹 带1kg负载 螺旋 五角星",
    "真实实验数据": "气源压力 气源压力为0.6MPa 实验过程中 设置气源压力 比例阀 位移传感器 控制量 气缸压力 RMSE eRMS eavg 轨迹跟踪误差",
    "日志分析流程": "target actual error RMSE eRMS eavg max_error 气源压力 比例阀 位移传感器 控制量",
    "补充哪些字段": "气源压力 比例阀电压 控制量 气缸压力 位移传感器 采样时间 负载",
}


def clean_extracted_text(text: str) -> str:
    """Clean extracted text without trying to repair complex formulas."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t\f\v]+", " ", normalized)
    lines = [line.strip() for line in normalized.split("\n")]
    non_empty_lines = [line for line in lines if line]
    normalized = "\n".join(non_empty_lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    normalized = re.sub(r" {2,}", " ", normalized)
    return normalized.strip()


def split_text(
    text: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text by character length with overlap between adjacent chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    normalized = clean_extracted_text(text)
    if not normalized:
        return []

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(normalized), step):
        chunk = normalized[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(normalized):
            break
    return chunks


def extract_pdf_chunks(
    pdf_path: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Extract page-aware chunks from a PDF using PyMuPDF."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    import fitz

    chunks: list[DocumentChunk] = []
    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            page_text = clean_extracted_text(page.get_text("text", sort=True))
            page_chunks = split_text(
                page_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for chunk_index, chunk in enumerate(page_chunks):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{pdf_path.stem}_p{page_number}_c{chunk_index}",
                        source=pdf_path.name,
                        page=page_number,
                        text=chunk,
                    )
                )
    return chunks


def extract_markdown_chunks(
    md_path: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Extract chunks from a Markdown file for tests and local notes."""

    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")

    text = clean_extracted_text(md_path.read_text(encoding="utf-8"))
    return [
        DocumentChunk(
            chunk_id=f"{md_path.stem}_p1_c{chunk_index}",
            source=md_path.name,
            page=1,
            text=chunk,
        )
        for chunk_index, chunk in enumerate(
            split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
    ]


def save_chunks(chunks: list[DocumentChunk], path: Path) -> None:
    """Save chunks as JSONL."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for chunk in chunks:
            output.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[DocumentChunk]:
    """Load chunks from JSONL."""

    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    chunks: list[DocumentChunk] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                chunks.append(DocumentChunk(**json.loads(stripped)))
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid chunk JSON at {path}:{line_number}") from exc
    return chunks


def build_index_metadata(chunks: list[DocumentChunk], vectorizer: Any) -> dict[str, Any]:
    """Build version metadata for a persisted local TF-IDF index."""

    source_counts = Counter(chunk.source for chunk in chunks)
    source_pages: dict[str, set[int]] = defaultdict(set)
    for chunk in chunks:
        source_pages[chunk.source].add(int(chunk.page))

    params = vectorizer.get_params()
    vectorizer_summary = {
        "class": type(vectorizer).__name__,
        "analyzer": params.get("analyzer"),
        "ngram_range": list(params.get("ngram_range", ())),
        "max_features": params.get("max_features"),
        "sublinear_tf": params.get("sublinear_tf"),
        "norm": params.get("norm"),
        "lowercase": params.get("lowercase"),
    }
    sources = [
        {
            "source": source,
            "chunk_count": int(source_counts[source]),
            "pages": sorted(source_pages[source]),
        }
        for source in sorted(source_counts)
    ]

    return {
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "vectorizer": vectorizer_summary,
        "chunk_count": len(chunks),
        "sources": sources,
        "created_at": datetime.now(UTC).isoformat(),
    }


def save_index_metadata(metadata: dict[str, Any], path: Path) -> None:
    """Save index metadata as stable UTF-8 JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_index_metadata(path: Path) -> dict[str, Any]:
    """Load index metadata before sklearn deserialization."""

    if not path.exists():
        raise RagIndexVersionError(
            "Paper RAG index is a legacy index without metadata.\n"
            f"- Current sklearn version: {sklearn.__version__}\n"
            "- Index sklearn version: unknown (metadata missing)\n"
            f"- Rebuild command: {REBUILD_INDEX_COMMAND}"
        )
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RagIndexVersionError(
            "Paper RAG index metadata is invalid JSON.\n"
            f"- Metadata path: {path}\n"
            f"- Current sklearn version: {sklearn.__version__}\n"
            f"- Rebuild command: {REBUILD_INDEX_COMMAND}"
        ) from exc
    if not isinstance(metadata, dict):
        raise RagIndexVersionError(
            "Paper RAG index metadata must be a JSON object.\n"
            f"- Metadata path: {path}\n"
            f"- Rebuild command: {REBUILD_INDEX_COMMAND}"
        )
    return metadata


def validate_index_metadata(metadata: dict[str, Any]) -> None:
    """Validate metadata compatibility before loading joblib artifacts."""

    index_schema_version = metadata.get("index_schema_version")
    index_sklearn_version = metadata.get("sklearn_version")

    if index_schema_version != INDEX_SCHEMA_VERSION:
        raise RagIndexVersionError(
            "Paper RAG index schema version is incompatible.\n"
            f"- Current schema version: {INDEX_SCHEMA_VERSION}\n"
            f"- Index schema version: {index_schema_version}\n"
            f"- Current sklearn version: {sklearn.__version__}\n"
            f"- Index sklearn version: {index_sklearn_version}\n"
            f"- Rebuild command: {REBUILD_INDEX_COMMAND}"
        )

    if index_sklearn_version != sklearn.__version__:
        raise RagIndexVersionError(
            "Paper RAG index sklearn version is incompatible.\n"
            f"- Current sklearn version: {sklearn.__version__}\n"
            f"- Index sklearn version: {index_sklearn_version}\n"
            f"- Rebuild command: {REBUILD_INDEX_COMMAND}"
        )


def build_tfidf_index(chunks: list[DocumentChunk], index_dir: Path) -> None:
    """Build and persist a local TF-IDF index."""

    if not chunks:
        raise ValueError("chunks must not be empty")

    index_dir.mkdir(parents=True, exist_ok=True)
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
    save_index_metadata(
        build_index_metadata(chunks, vectorizer),
        index_dir / INDEX_METADATA_FILENAME,
    )


def load_tfidf_index(index_dir: Path) -> tuple[list[DocumentChunk], Any, Any]:
    """Load chunks, vectorizer, and sparse TF-IDF matrix."""

    chunks_path = index_dir / "chunks.jsonl"
    vectorizer_path = index_dir / "tfidf_vectorizer.joblib"
    matrix_path = index_dir / "tfidf_matrix.npz"
    metadata_path = index_dir / INDEX_METADATA_FILENAME
    missing = [
        str(path)
        for path in [chunks_path, vectorizer_path, matrix_path]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Paper RAG index is incomplete. Missing: " + ", ".join(missing)
        )

    metadata = load_index_metadata(metadata_path)
    validate_index_metadata(metadata)

    return (
        load_chunks(chunks_path),
        joblib.load(vectorizer_path),
        sparse.load_npz(matrix_path),
    )


def retrieve(query: str, index_dir: Path, top_k: int = 5) -> list[dict]:
    """Retrieve top-k chunks from the local TF-IDF index."""

    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    chunks, vectorizer, matrix = load_tfidf_index(index_dir)
    expanded_query = expand_query(query)
    query_vector = vectorizer.transform([expanded_query])
    scores = (matrix @ query_vector.T).toarray().ravel()
    ranked_indices = scores.argsort()[::-1][: min(top_k, len(chunks))]

    results: list[dict] = []
    for rank, index in enumerate(ranked_indices, start=1):
        chunk = chunks[int(index)]
        results.append(
            {
                "rank": rank,
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "page": chunk.page,
                "score": float(scores[int(index)]),
                "text": chunk.text,
            }
        )
    return results


def expand_query(query: str) -> str:
    """Expand domain terms to improve local TF-IDF recall."""

    expanded_terms = [query]
    lowered_query = query.lower()
    for term, expansion in QUERY_EXPANSIONS.items():
        if term.lower() in lowered_query:
            expanded_terms.append(expansion)
    return " ".join(expanded_terms)


def format_retrieval_results(results: list[dict], max_chars: int = 500) -> str:
    """Format retrieval results for terminal reading."""

    if not results:
        return "No retrieval results found."

    blocks: list[str] = []
    for result in results:
        text = str(result["text"]).strip()
        preview = text[:max_chars]
        if len(text) > max_chars:
            preview += "..."
        blocks.append(
            "\n".join(
                [
                    (
                        f"[{result['rank']}] source={result['source']} | "
                        f"page={result['page']} | score={result['score']:.4f}"
                    ),
                    f"chunk_id={result['chunk_id']}",
                    "text:",
                    preview,
                ]
            )
        )
    return "\n\n".join(blocks)
