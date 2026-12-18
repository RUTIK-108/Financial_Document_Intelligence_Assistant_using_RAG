"""Central configuration. Every tunable lives here and can be overridden from .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional at import time (e.g. in unit tests)
    pass

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # LLM
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    temperature: float = 0.1  # low temperature -> factual, repeatable answers

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )

    # Chunking (characters). all-MiniLM-L6-v2 truncates at 256 tokens (~1000 chars),
    # so 800-char chunks stay fully inside the model's window.
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 120))

    # Reading text inside images (screenshots, scanned pages) with Gemini vision at index time
    vision_ocr: bool = field(default_factory=lambda: os.getenv("VISION_OCR", "true").lower() in ("1", "true", "yes"))
    vision_min_coverage: float = field(default_factory=lambda: float(os.getenv("VISION_MIN_COVERAGE", "0.1")))

    # Retrieval
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))  # passages sent to the LLM
    candidate_k: int = field(default_factory=lambda: _env_int("CANDIDATE_K", 20))  # per-retriever pool
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))  # RRF smoothing constant

    # Paths
    index_dir: Path = ROOT_DIR / "index"
    upload_dir: Path = ROOT_DIR / "data" / "uploads"
    reports_dir: Path = ROOT_DIR / "reports"


settings = Settings()
