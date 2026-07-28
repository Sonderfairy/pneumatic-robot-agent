from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when application configuration is invalid."""


def _positive_int(name: str, value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer, got {value!r}") from exc
    if parsed <= 0:
        raise ConfigurationError(f"{name} must be positive, got {parsed}")
    return parsed


def _positive_float(name: str, value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be numeric, got {value!r}") from exc
    if parsed <= 0:
        raise ConfigurationError(f"{name} must be positive, got {parsed}")
    return parsed


def _boolean(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be true or false, got {value!r}")


@dataclass(frozen=True)
class AppConfig:
    app_env: str = "local"
    llm_backend: str = "mock"
    retriever_mode: str = "tfidf"
    top_k: int = 3
    mindie_base_url: str = "http://127.0.0.1:1025"
    mindie_chat_path: str = "/v1/chat/completions"
    mindie_models_path: str = "/v1/models"
    mindie_model: str = ""
    mindie_api_key: str = ""
    mindie_timeout_seconds: float = 120.0
    mindie_verify_tls: bool = False
    knowledge_dir: Path = Path("data/raw")
    chunks_path: Path = Path("data/processed/chunks.jsonl")
    faiss_index_path: Path = Path("indexes/faiss.index")
    faiss_meta_path: Path = Path("indexes/faiss_metadata.json")
    embedding_model_path: str = ""
    embedding_model_name: str = "BAAI/bge-small-zh-v1.5"
    output_root: Path = Path("outputs")
    persistent_output_root: Path = Path("outputs/ascend_runs")
    existing_model_name: str = ""
    existing_api_key: str = ""
    existing_base_url: str = ""
    chunk_size: int = 900
    chunk_overlap: int = 150

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "AppConfig":
        env = os.environ if environ is None else environ
        config = cls(
            app_env=env.get("APP_ENV", "local"),
            llm_backend=env.get("LLM_BACKEND", "mock").lower(),
            retriever_mode=env.get("RETRIEVER_MODE", "tfidf").lower(),
            top_k=_positive_int("TOP_K", env.get("TOP_K", "3")),
            mindie_base_url=env.get("MINDIE_BASE_URL", "http://127.0.0.1:1025").rstrip("/"),
            mindie_chat_path=env.get("MINDIE_CHAT_PATH", "/v1/chat/completions"),
            mindie_models_path=env.get("MINDIE_MODELS_PATH", "/v1/models"),
            mindie_model=env.get("MINDIE_MODEL", ""),
            mindie_api_key=env.get("MINDIE_API_KEY", ""),
            mindie_timeout_seconds=_positive_float(
                "MINDIE_TIMEOUT_SECONDS", env.get("MINDIE_TIMEOUT_SECONDS", "120")
            ),
            mindie_verify_tls=_boolean(
                "MINDIE_VERIFY_TLS", env.get("MINDIE_VERIFY_TLS", "false")
            ),
            knowledge_dir=Path(env.get("KNOWLEDGE_DIR", "data/raw")),
            chunks_path=Path(env.get("CHUNKS_PATH", "data/processed/chunks.jsonl")),
            faiss_index_path=Path(env.get("FAISS_INDEX_PATH", "indexes/faiss.index")),
            faiss_meta_path=Path(env.get("FAISS_META_PATH", "indexes/faiss_metadata.json")),
            embedding_model_path=env.get("EMBEDDING_MODEL_PATH", ""),
            embedding_model_name=env.get("EMBEDDING_MODEL_NAME", "BAAI/bge-small-zh-v1.5"),
            output_root=Path(env.get("OUTPUT_ROOT", "outputs")),
            persistent_output_root=Path(
                env.get("PERSISTENT_OUTPUT_ROOT", "outputs/ascend_runs")
            ),
            existing_model_name=env.get("MODEL_NAME", ""),
            existing_api_key=env.get("OPENAI_API_KEY", ""),
            existing_base_url=env.get("OPENAI_BASE_URL", ""),
            chunk_size=_positive_int("CHUNK_SIZE", env.get("CHUNK_SIZE", "900")),
            chunk_overlap=int(env.get("CHUNK_OVERLAP", "150")),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.llm_backend not in {"mock", "existing", "mindie"}:
            raise ConfigurationError(
                "LLM_BACKEND must be one of mock, existing, mindie; "
                f"got {self.llm_backend!r}"
            )
        if self.retriever_mode not in {"tfidf", "faiss", "hybrid"}:
            raise ConfigurationError(
                "RETRIEVER_MODE must be one of tfidf, faiss, hybrid; "
                f"got {self.retriever_mode!r}"
            )
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError(
                "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE"
            )
        if not self.mindie_base_url.startswith(("http://", "https://")):
            raise ConfigurationError("MINDIE_BASE_URL must start with http:// or https://")
        for name, value in (
            ("MINDIE_CHAT_PATH", self.mindie_chat_path),
            ("MINDIE_MODELS_PATH", self.mindie_models_path),
        ):
            if not value.startswith("/"):
                raise ConfigurationError(f"{name} must start with '/'")

    def public_dict(self) -> dict[str, Any]:
        """Return configuration safe for logs and run manifests."""

        return {
            "app_env": self.app_env,
            "llm_backend": self.llm_backend,
            "retriever_mode": self.retriever_mode,
            "top_k": self.top_k,
            "mindie_base_url": self.mindie_base_url,
            "mindie_chat_path": self.mindie_chat_path,
            "mindie_model": self.mindie_model,
            "mindie_api_key_configured": bool(self.mindie_api_key),
            "mindie_verify_tls": self.mindie_verify_tls,
            "embedding_model": self.embedding_model_path or self.embedding_model_name,
        }
