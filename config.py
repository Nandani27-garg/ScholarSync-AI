"""Central configuration for ScholarSync AI."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


def _detect_tesseract() -> str:
    env_cmd = os.getenv("TESSERACT_CMD", "").strip().strip('"').strip("'")
    if env_cmd and Path(env_cmd).exists():
        return env_cmd
    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return path
    return ""


@dataclass(frozen=True)
class AppConfig:
    app_name: str = "ScholarSync AI"
    app_subtitle: str = "Autonomous Research Paper Assistant Using RAG"
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    chroma_dir: Path = BASE_DIR / "data" / "chroma_db"
    exports_dir: Path = BASE_DIR / "data" / "exports"
    evaluations_dir: Path = BASE_DIR / "data" / "evaluations"
    db_path: Path = BASE_DIR / "data" / "scholarsync.db"
    auth_db_path: Path = BASE_DIR / "data" / "users.db"

    # LLM settings
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower())
    gemini_api_key: str = field(
        default_factory=lambda: (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    )
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip())
    gemini_fallback_models: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            m.strip()
            for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-2.5-flash-lite,gemini-3.5-flash").split(",")
            if m.strip()
        )
    )
    llm_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3")))
    llm_retry_base_delay: float = field(default_factory=lambda: float(os.getenv("LLM_RETRY_BASE_DELAY", "1.0")))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())

    # Embedding & vector store settings
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip())
    chroma_collection: str = "scholarsync_chunks"

    # Chunking & retrieval defaults
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "200")))
    default_top_k: int = field(default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "5")))

    # Upload & OCR limits
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "50")))
    min_chars_per_page_for_text: int = 60
    ocr_dpi: int = 200
    tesseract_cmd: str = field(default_factory=_detect_tesseract)

    def ensure_directories(self) -> None:
        for directory in (
            self.data_dir,
            self.uploads_dir,
            self.processed_dir,
            self.chroma_dir,
            self.exports_dir,
            self.evaluations_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def for_user(self, user_id: int) -> "AppConfig":
        """Return an isolated AppConfig scoped strictly to ``user_<id>`` storage and collection."""
        uid = int(user_id)
        if uid < 1:
            raise ValueError("user_id must be a positive integer.")
        user_dir = self.data_dir / f"user_{uid}"
        scoped = replace(
            self,
            uploads_dir=user_dir / "uploads",
            processed_dir=user_dir / "processed",
            chroma_dir=user_dir / "chroma_db",
            exports_dir=user_dir / "exports",
            evaluations_dir=user_dir / "evaluations",
            db_path=user_dir / "scholarsync.db",
            chroma_collection=f"scholarsync_user_{uid}",
        )
        scoped.ensure_directories()
        return scoped


def get_config() -> AppConfig:
    """Load fresh configuration from environment variables and ensure directories exist."""
    load_dotenv(BASE_DIR / ".env", override=True)
    cfg = AppConfig()
    cfg.ensure_directories()
    return cfg


def get_user_config(user_id: int, base_config: AppConfig | None = None) -> AppConfig:
    """Return a user-isolated AppConfig with user_<id> folders and ChromaDB collection."""
    cfg = base_config or get_config()
    return cfg.for_user(user_id)


LATEX_MATH_INSTRUCTION = (
    "When presenting mathematical formulas, equations, variables, Greek symbols, summations, "
    "integrals, or fractions from the source documents, reconstruct and format them cleanly in "
    "valid standard LaTeX ($...$ for inline math and $$...$$ for display equations) rather than "
    "echoing broken or duplicated raw PDF Unicode glyphs."
)

STRICT_RAG_SYSTEM_PROMPT = (
    "You are ScholarSync AI, an academic research assistant. Answer questions using the "
    "provided retrieved research-document context. Do not invent facts, findings, statistics, "
    "citations, authors, or page numbers. If the retrieved context does not contain enough "
    "evidence, clearly state that the answer cannot be established from the uploaded documents. "
    "Attach source-document names and page numbers to supporting claims. "
    + LATEX_MATH_INSTRUCTION
)
