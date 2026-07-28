from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.rag.ingestion import build_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description="Build stable JSONL chunks from PDF/Markdown/TXT.")
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    args = parser.parse_args()
    try:
        result = build_corpus(
            args.input,
            args.output,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Corpus build failed: {exc}", file=sys.stderr)
        return 1
    summary = {
        "status": result.status,
        "documents": result.document_count,
        "pages": result.page_count,
        "chunks": result.chunk_count,
        "abnormal_files": result.skipped_count,
        "errors": result.errors,
        "output": str(args.output),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result.status in {"success", "partial_success"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
