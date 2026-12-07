"""Central configuration.

Everything that was scattered across Colab cells (API keys from ``userdata``,
index names, model names, paths) lives here and is read from environment
variables, optionally loaded from a ``.env`` file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Repository root (src/financial_analyst/config.py -> repo root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Values are read from the environment when created."""

    # --- Pinecone -----------------------------------------------------------
    index_name: str = field(default_factory=lambda: _env("PINECONE_INDEX", "big-tech-rag-2026"))
    namespace: str = field(default_factory=lambda: _env("PINECONE_NAMESPACE", "financial-reports"))
    embedding_dimension: int = 1536
    # Metadata "text" preview stored with each vector. 1000 matches the index
    # that was built from the notebook; only change it for a fresh index.
    text_preview_chars: int = field(default_factory=lambda: _env_int("TEXT_PREVIEW_CHARS", 1000))

    # --- Models (all through OpenRouter unless noted) -----------------------
    reasoning_model: str = field(default_factory=lambda: _env("REASONING_MODEL", "openai/gpt-4o"))
    fast_model: str = field(default_factory=lambda: _env("FAST_MODEL", "openai/gpt-4o-mini"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "text-embedding-3-small"))
    # Chunk summaries at ingestion time use DeepSeek directly.
    enrichment_model: str = field(default_factory=lambda: _env("ENRICHMENT_MODEL", "deepseek-chat"))

    # --- Retrieval ----------------------------------------------------------
    hybrid_alpha: float = field(default_factory=lambda: _env_float("HYBRID_ALPHA", 0.7))  # 1.0 = dense only
    top_k_per_query: int = field(default_factory=lambda: _env_int("TOP_K_PER_QUERY", 10))
    multi_query_count: int = field(default_factory=lambda: _env_int("MULTI_QUERY_COUNT", 3))
    rerank_top_n: int = field(default_factory=lambda: _env_int("RERANK_TOP_N", 10))
    answer_context_docs: int = field(default_factory=lambda: _env_int("ANSWER_CONTEXT_DOCS", 8))
    max_context_chars: int = field(default_factory=lambda: _env_int("MAX_CONTEXT_CHARS", 12000))

    # --- Memory -------------------------------------------------------------
    memory_turns: int = field(default_factory=lambda: _env_int("MEMORY_TURNS", 3))

    # --- Paths --------------------------------------------------------------
    cache_dir: Path = field(default_factory=lambda: Path(_env("CACHE_DIR", str(PROJECT_ROOT / "cache"))))
    pdf_dir: Path = field(default_factory=lambda: Path(_env("PDF_DIR", str(PROJECT_ROOT / "data" / "pdfs"))))
    bm25_path: Path = field(
        default_factory=lambda: Path(_env("BM25_PATH", str(PROJECT_ROOT / "artifacts" / "bm25_params.json")))
    )

    # --- Keys (read lazily so importing the package never fails) ------------
    @property
    def openrouter_api_key(self) -> str | None:
        return _env("OPENROUTER_API_KEY")

    @property
    def deepseek_api_key(self) -> str | None:
        return _env("DEEPSEEK_API_KEY")

    @property
    def pinecone_api_key(self) -> str | None:
        return _env("PINECONE_API_KEY")


def get_settings() -> Settings:
    """Return fresh settings (cheap; re-reads the environment)."""
    return Settings()


def require_key(value: str | None, name: str) -> str:
    """Return ``value`` or raise a clear error naming the missing variable."""
    if not value:
        raise RuntimeError(
            f"Missing required environment variable {name}. "
            "Copy .env.example to .env and fill it in."
        )
    return value


def configure_tracing() -> bool:
    """Enable LangSmith tracing only when a key is present. Returns True if enabled."""
    key = _env("LANGSMITH_API_KEY")
    if not key:
        return False
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    os.environ.setdefault("LANGCHAIN_PROJECT", "Big-Tech-RAG-Analysis")
    return True
