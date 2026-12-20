"""Settings, read from .env / environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _optional_float(name: str) -> float | None:
    value = _env(name, "")
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    # LLM: anthropic | openai | azure | ollama
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "anthropic"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "claude-sonnet-5-5"))
    # Left unset by default: newer Claude models only accept the default temperature
    llm_temperature: float | None = field(default_factory=lambda: _optional_float("LLM_TEMPERATURE"))

    # Embeddings: fastembed | openai | azure | ollama | huggingface
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "fastembed"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))

    # Vector store (Chroma)
    chroma_dir: Path = field(default_factory=lambda: PROJECT_ROOT / _env("CHROMA_DIR", "chroma_db"))
    collection: str = field(default_factory=lambda: _env("CHROMA_COLLECTION", "supply_chain"))
    docs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / _env("DOCS_DIR", "data/docs"))

    # Chunking & retrieval
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "120")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))

    # Agent loop limits
    max_rewrites: int = field(default_factory=lambda: int(_env("MAX_REWRITES", "2")))
    max_regenerations: int = field(default_factory=lambda: int(_env("MAX_REGENERATIONS", "1")))


settings = Settings()
