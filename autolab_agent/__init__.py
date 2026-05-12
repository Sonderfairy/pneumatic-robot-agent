"""Utilities for offline pneumatic robot experiment log analysis."""

from .safety_checker import (
    SafetyCheckResult,
    SafetyIssue,
    check_experiment_config,
)
from .batch_analyzer import analyze_log_directory, analyze_log_file, build_batch_report
from .paper_rag import (
    DocumentChunk,
    build_tfidf_index,
    clean_extracted_text,
    expand_query,
    extract_markdown_chunks,
    extract_pdf_chunks,
    format_retrieval_results,
    load_chunks,
    load_tfidf_index,
    retrieve,
    save_chunks,
    split_text,
)
from .rag_answerer import (
    answer_with_llm,
    build_rag_context,
    build_rag_prompt,
    load_cached_answer,
    make_cache_key,
    save_cached_answer,
)
from .io_utils import write_csv_utf8_sig, write_markdown
from .trajectory_metrics import TrajectoryMetrics, compute_metrics, rmse

__all__ = [
    "SafetyCheckResult",
    "SafetyIssue",
    "DocumentChunk",
    "TrajectoryMetrics",
    "analyze_log_directory",
    "analyze_log_file",
    "answer_with_llm",
    "build_batch_report",
    "build_rag_context",
    "build_rag_prompt",
    "build_tfidf_index",
    "check_experiment_config",
    "clean_extracted_text",
    "compute_metrics",
    "expand_query",
    "extract_markdown_chunks",
    "extract_pdf_chunks",
    "format_retrieval_results",
    "load_cached_answer",
    "load_chunks",
    "load_tfidf_index",
    "make_cache_key",
    "retrieve",
    "rmse",
    "save_chunks",
    "save_cached_answer",
    "split_text",
    "write_csv_utf8_sig",
    "write_markdown",
]
