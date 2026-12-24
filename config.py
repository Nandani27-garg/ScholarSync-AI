"""Central configuration for ScholarSync AI (100% local LLM + persistent storage paths)."""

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


def _read_secret_or_env(*keys: str, default: str = "") -> str:
    """Read configuration value from environment variables or Streamlit st.secrets if present."""
    for key in keys:
        val = os.getenv(key, "").strip()
        if val:
            return val
    try:
        import streamlit as st

        secrets_obj = getattr(st, "secrets", None)
        if secrets_obj is not None:
            for key in keys:
                raw_val = (
                    secrets_obj.get(key)
                    if hasattr(secrets_obj, "get")
                    else (secrets_obj[key] if key in secrets_obj else None)
                )
                if raw_val is not None and str(raw_val).strip():
                    return str(raw_val).strip()
    except Exception:
        pass
    return default


def _parse_bool_env(key: str, default: bool = False) -> bool:
    raw = os.getenv(key, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _resolve_path_env(env_key: str, default_rel: Path) -> Path:
    raw = os.getenv(env_key, "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (BASE_DIR / p)
    return default_rel


def _resolve_data_dir() -> Path:
    return _resolve_path_env("SCHOLARSYNC_DATA_DIR", BASE_DIR / "data")


def _resolve_adapter_dir() -> Path:
    return _resolve_path_env("LORA_ADAPTER_DIR", BASE_DIR / "models" / "scholarsync-lora-adapter")


@dataclass(frozen=True)
class AppConfig:
    app_name: str = "ScholarSync AI"
    app_subtitle: str = "Autonomous Research Paper Assistant Using RAG"
    base_dir: Path = BASE_DIR
    data_dir: Path = field(default_factory=_resolve_data_dir)
    uploads_dir: Path = field(default_factory=lambda: _resolve_data_dir() / "uploads")
    processed_dir: Path = field(default_factory=lambda: _resolve_data_dir() / "processed")
    chroma_dir: Path = field(default_factory=lambda: _resolve_data_dir() / "chroma_db")
    exports_dir: Path = field(default_factory=lambda: _resolve_data_dir() / "exports")
    evaluations_dir: Path = field(default_factory=lambda: _resolve_data_dir() / "evaluations")
    db_path: Path = field(default_factory=lambda: _resolve_data_dir() / "scholarsync.db")
    auth_db_path: Path = field(default_factory=lambda: _resolve_data_dir() / "users.db")
    models_dir: Path = BASE_DIR / "models"
    training_outputs_dir: Path = BASE_DIR / "training" / "outputs"

    # Hybrid LLM Settings (Local PEFT LoRA on PC + Cloud Fallback on Streamlit Community Cloud)
    llm_mode: str = field(default_factory=lambda: _read_secret_or_env("LLM_MODE", default="auto").lower())
    llm_provider: str = field(default_factory=lambda: _read_secret_or_env("LLM_PROVIDER", default="local").lower())
    local_llm_model: str = field(
        default_factory=lambda: _read_secret_or_env("LOCAL_LLM_MODEL", default="Qwen/Qwen2.5-0.5B-Instruct")
    )
    lora_adapter_dir: Path = field(default_factory=_resolve_adapter_dir)
    require_lora_adapter: bool = field(default_factory=lambda: _parse_bool_env("REQUIRE_LORA_ADAPTER", default=False))
    local_files_only: bool = field(default_factory=lambda: _parse_bool_env("LOCAL_FILES_ONLY", default=False))
    llm_metadata_extraction: bool = field(
        default_factory=lambda: _parse_bool_env("LLM_METADATA_EXTRACTION", default=False)
    )

    # Cloud Lightweight Fallback (Gemini primary when configured on Streamlit Cloud + HF secondary)
    gemini_api_key: str = field(
        default_factory=lambda: _read_secret_or_env("GEMINI_API_KEY", "GOOGLE_API_KEY", default="")
    )
    gemini_model: str = field(
        default_factory=lambda: _read_secret_or_env("GEMINI_MODEL", default="gemini-3.5-flash-lite")
    )
    gemini_fallback_models: tuple[str, ...] = ("gemini-2.5-flash-lite", "gemini-3.5-flash")
    hf_token: str = field(
        default_factory=lambda: _read_secret_or_env("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HF_API_TOKEN", default="")
    )
    hf_adapter_repo: str = field(
        default_factory=lambda: _read_secret_or_env("HF_ADAPTER_REPO", default="nandani27/scholarsync-qwen-lora")
    )
    hf_inference_model: str = field(
        default_factory=lambda: _read_secret_or_env("HF_INFERENCE_MODEL", default="Qwen/Qwen2.5-1.5B-Instruct")
    )
    hf_inference_endpoint: str = field(
        default_factory=lambda: _read_secret_or_env("HF_INFERENCE_ENDPOINT", default="")
    )
    llm_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3")))
    llm_retry_base_delay: float = field(default_factory=lambda: float(os.getenv("LLM_RETRY_BASE_DELAY", "1.0")))

    # Embedding, Reranking & Vector Store Settings
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip())
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "384")))
    chroma_collection: str = "scholarsync_chunks"
    enable_reranker: bool = field(default_factory=lambda: _parse_bool_env("ENABLE_RERANKER", default=False))
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
    )

    # Persistent Cloud Database & Vector Storage (Optional Supabase Postgres + pgvector; SQLite/ChromaDB fallback)
    database_url: str = field(
        default_factory=lambda: _read_secret_or_env("DATABASE_URL", "SUPABASE_DB_URL", default="")
    )
    vector_store_backend: str = field(
        default_factory=lambda: _read_secret_or_env("VECTOR_STORE_BACKEND", default="auto").lower()
    )
    pgvector_url: str = field(
        default_factory=lambda: _read_secret_or_env("PGVECTOR_URL", "DATABASE_URL", "SUPABASE_DB_URL", default="")
    )
    pgvector_table: str = field(
        default_factory=lambda: _read_secret_or_env("PGVECTOR_TABLE", default="document_chunks")
    )
    workspace_user_id: int = 1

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
            workspace_user_id=uid,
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


INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I could not find sufficient information in the uploaded research papers to answer this question."
)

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
    "evidence to answer the question, state clearly: "
    f"\"{INSUFFICIENT_EVIDENCE_MESSAGE}\" "
    "Attach source-document names and page numbers in [DocumentName, p. PageNumber] format to supporting claims. "
    + LATEX_MATH_INSTRUCTION
)
