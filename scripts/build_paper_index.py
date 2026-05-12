from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from autolab_agent.paper_rag import (
    build_tfidf_index,
    extract_markdown_chunks,
    extract_pdf_chunks,
)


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

    build_tfidf_index(all_chunks, index_dir)
    print(f"Index saved to {index_dir}")


if __name__ == "__main__":
    main()
