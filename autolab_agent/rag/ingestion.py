from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .chunking import split_text_spans, stable_chunk_id, stable_document_id
from .schemas import DocumentChunk, save_chunks_jsonl


SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class CorpusBuildResult:
    document_count: int = 0
    page_count: int = 0
    chunk_count: int = 0
    skipped_count: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)
    chunks: list[DocumentChunk] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.errors and not self.chunks:
            return "failed"
        if self.errors:
            return "partial_success"
        return "success"


def _source_name(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def _build_chunks_for_text(
    text: str,
    *,
    source: str,
    page: int | None,
    chunk_size: int,
    chunk_overlap: int,
    detect_sections: bool,
) -> list[DocumentChunk]:
    document_id = stable_document_id(source)
    return [
        DocumentChunk(
            chunk_id=stable_chunk_id(document_id, page, span.start, span.text),
            text=span.text,
            source=source,
            page=page,
            section=span.section,
            document_id=document_id,
            char_start=span.start,
            char_end=span.end,
            metadata={},
        )
        for span in split_text_spans(
            text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            detect_sections=detect_sections,
        )
    ]


def parse_document(
    path: Path,
    *,
    root: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> tuple[list[DocumentChunk], int]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported document type: {suffix}")
    source = _source_name(path, root)
    if suffix == ".pdf":
        try:
            import fitz
        except ImportError as exc:
            raise RuntimeError("PDF parsing requires pymupdf") from exc
        chunks: list[DocumentChunk] = []
        with fitz.open(path) as document:
            page_count = len(document)
            for page_number, page in enumerate(document, start=1):
                chunks.extend(
                    _build_chunks_for_text(
                        page.get_text("text", sort=True),
                        source=source,
                        page=page_number,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        detect_sections=False,
                    )
                )
        return chunks, page_count
    text = path.read_text(encoding="utf-8")
    return (
        _build_chunks_for_text(
            text,
            source=source,
            page=None,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            detect_sections=suffix in {".md", ".markdown"},
        ),
        0,
    )


def build_corpus(
    input_dir: Path,
    output_path: Path,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> CorpusBuildResult:
    if not input_dir.exists():
        raise FileNotFoundError(f"Knowledge directory not found: {input_dir}")
    result = CorpusBuildResult()
    documents = sorted(
        path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    for path in documents:
        try:
            chunks, pages = parse_document(
                path,
                root=input_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            result.document_count += 1
            result.page_count += pages
            result.chunks.extend(chunks)
        except (OSError, RuntimeError, ValueError) as exc:
            result.errors.append({"source": str(path), "error": str(exc)})
    result.chunk_count = len(result.chunks)
    result.skipped_count = len(result.errors)
    save_chunks_jsonl(result.chunks, output_path)
    return result
