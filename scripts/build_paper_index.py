from __future__ import annotations

import shutil
from pathlib import Path
import sys
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from autolab_agent.paper_rag import (
    build_tfidf_index,
    extract_markdown_chunks,
    extract_pdf_chunks,
)


def backup_existing_index(index_dir: Path) -> Path | None:
    """Back up and remove an existing local RAG index before rebuilding it."""

    if not index_dir.exists() or not any(index_dir.iterdir()):
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = index_dir.with_name(f"{index_dir.name}_backup_{timestamp}")
    counter = 1
    while backup_dir.exists():
        backup_dir = index_dir.with_name(
            f"{index_dir.name}_backup_{timestamp}_{counter}"
        )
        counter += 1

    shutil.copytree(index_dir, backup_dir)
    shutil.rmtree(index_dir)
    return backup_dir


def main() -> None:
    papers_dir = Path("data/papers")
    index_dir = Path("data/rag_index")

    if not papers_dir.exists():
        papers_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created {papers_dir}. Please put thesis PDFs or Markdown notes there.")
        return

    documents = sorted(papers_dir.glob("*.pdf")) + sorted(papers_dir.glob("*.md"))
    if not documents:
        print(f"No .pdf or .md documents found in {papers_dir}.")
        print("Please put your paper at data/papers/senior_thesis.pdf and run again.")
        return

    print(f"Found {len(documents)} document(s).")
    all_chunks = []
    for document in documents:
        if document.suffix.lower() == ".pdf":
            chunks = extract_pdf_chunks(document)
        else:
            chunks = extract_markdown_chunks(document)
        all_chunks.extend(chunks)
        print(f"- {document}: {len(chunks)} chunks")

    print(f"Total chunks: {len(all_chunks)}")
    if not all_chunks:
        print(
            "No text chunks were extracted. The PDF may be scanned or its text may be unavailable."
        )
        return

    backup_dir = backup_existing_index(index_dir)
    if backup_dir is not None:
        print(f"Existing index backed up to {backup_dir}")

    build_tfidf_index(all_chunks, index_dir)
    print(f"Index saved to {index_dir}")


if __name__ == "__main__":
    main()
