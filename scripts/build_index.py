from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.config import AppConfig
from autolab_agent.rag.faiss_retriever import build_faiss_from_chunks
from autolab_agent.rag.tfidf_retriever import TfidfRetriever


def main() -> int:
    config = AppConfig.from_env()
    parser = argparse.ArgumentParser(description="Build TF-IDF or FAISS retrieval artifacts.")
    parser.add_argument("--chunks", type=Path, default=config.chunks_path)
    parser.add_argument("--retriever", choices=["tfidf", "faiss"], required=True)
    parser.add_argument("--index", type=Path, default=config.faiss_index_path)
    parser.add_argument("--metadata", type=Path, default=config.faiss_meta_path)
    parser.add_argument("--tfidf-dir", type=Path, default=Path("indexes/tfidf"))
    args = parser.parse_args()
    try:
        if args.retriever == "tfidf":
            retriever = TfidfRetriever.from_chunks_path(args.chunks)
            retriever.save(args.tfidf_dir)
            print(f"TF-IDF index built: chunks={len(retriever.chunks)}, output={args.tfidf_dir}")
        else:
            retriever = build_faiss_from_chunks(
                args.chunks,
                args.index,
                args.metadata,
                model_path=config.embedding_model_path,
                model_name=config.embedding_model_name,
            )
            print(
                f"FAISS index built: chunks={len(retriever.chunks)}, "
                f"index={args.index}, metadata={args.metadata}"
            )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Index build failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
