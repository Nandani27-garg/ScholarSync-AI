"""ScholarSync AI — Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from auth import AuthManager
from components.auth_ui import logout_user, render_auth_screen
from components.sidebar import render_sidebar
from components.styles import inject_custom_css
from config import get_config, get_user_config
from core.embedding_manager import EmbeddingManager
from core.ocr_processor import OCRProcessor
from core.rag_pipeline import RAGPipeline
from core.retrieval import SemanticRetriever
from core.vector_store import VectorStore
from database.db_manager import DatabaseManager
from pages import (
    comparison,
    dashboard,
    evaluation,
    library,
    reports,
    research_chat,
    research_gap,
    saved_research,
    settings,
    summarizer,
)
from services.chat_service import ChatService
from services.document_service import DocumentService
from services.llm_service import LLMService

st.set_page_config(
    page_title="ScholarSync AI — Autonomous Research Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _get_shared_ml_resources():
    cfg = get_config()
    embedding_manager = EmbeddingManager(cfg.embedding_model, local_files_only=cfg.local_files_only)
    ocr_processor = OCRProcessor()
    auth_manager = AuthManager(db_path=cfg.auth_db_path, database_url=cfg.database_url)
    return embedding_manager, ocr_processor, auth_manager


@st.cache_resource
def _get_user_storage(user_id: int):
    user_cfg = get_user_config(user_id)
    db = DatabaseManager(
        db_path=user_cfg.db_path,
        database_url=user_cfg.database_url,
        user_id=user_id,
    )
    vector_store = VectorStore(
        persist_dir=user_cfg.chroma_dir,
        collection_name=user_cfg.chroma_collection,
        backend=user_cfg.vector_store_backend,
        database_url=user_cfg.pgvector_url,
        table_name=user_cfg.pgvector_table,
        embedding_dim=user_cfg.embedding_dim,
        user_id=user_id,
    )
    return db, vector_store


def main() -> None:
    embedding_manager, ocr_processor, auth_manager = _get_shared_ml_resources()

    user_id = st.session_state.get("user_id")
    current_user = auth_manager.get_user_by_id(user_id) if user_id is not None else None
    if current_user is None:
        if user_id is not None:
            logout_user()
        inject_custom_css(theme=st.session_state.get("ui_theme", "dark"))
        render_auth_screen(auth_manager)
        return

    uid = int(current_user["user_id"])
    user_cfg = get_user_config(uid)
    db, vector_store = _get_user_storage(uid)

    runtime_mode = st.session_state.get("runtime_llm_mode", "")
    runtime_model = st.session_state.get("runtime_local_model", "")
    runtime_local_files_only = st.session_state.get("runtime_local_files_only", None)
    runtime_require_adapter = st.session_state.get("runtime_require_adapter", None)
    runtime_enable_reranker = st.session_state.get("runtime_enable_reranker", None)
    runtime_hf_token = st.session_state.get("runtime_hf_token", None)
    runtime_hf_adapter_repo = st.session_state.get("runtime_hf_adapter_repo", None)
    runtime_hf_model = st.session_state.get("runtime_hf_model", "")
    runtime_hf_endpoint = st.session_state.get("runtime_hf_endpoint", None)
    runtime_gemini_api_key = st.session_state.get("runtime_gemini_api_key", None)
    runtime_gemini_model = st.session_state.get("runtime_gemini_model", "")

    llm_service = LLMService(
        config=user_cfg,
        runtime_mode=runtime_mode or None,
        runtime_model=runtime_model or None,
        runtime_local_files_only=runtime_local_files_only,
        runtime_require_adapter=runtime_require_adapter,
        runtime_api_key=runtime_gemini_api_key,
        runtime_gemini_model=runtime_gemini_model or None,
        runtime_hf_token=runtime_hf_token,
        runtime_hf_adapter_repo=runtime_hf_adapter_repo,
        runtime_hf_model=runtime_hf_model or None,
        runtime_hf_endpoint=runtime_hf_endpoint,
    )

    retriever = SemanticRetriever(
        embedding_manager=embedding_manager,
        vector_store=vector_store,
        enable_reranker=runtime_enable_reranker,
    )
    rag_pipeline = RAGPipeline(retriever=retriever, llm_service=llm_service, db=db)
    doc_service = DocumentService(
        db=db,
        config=user_cfg,
        embedding_manager=embedding_manager,
        vector_store=vector_store,
        llm_service=llm_service,
    )
    chat_service = ChatService(db=db, rag_pipeline=rag_pipeline)

    selected_page, active_project_id, theme = render_sidebar(
        db=db,
        llm_configured=llm_service.is_configured(),
        tesseract_available=ocr_processor.is_available(),
        current_user=current_user,
        llm_info=llm_service.get_provider_info(),
    )
    inject_custom_css(theme=theme)

    ctx = {
        "config": user_cfg,
        "current_user": current_user,
        "db": db,
        "embedding_manager": embedding_manager,
        "vector_store": vector_store,
        "ocr_processor": ocr_processor,
        "llm_service": llm_service,
        "retriever": retriever,
        "rag_pipeline": rag_pipeline,
        "doc_service": doc_service,
        "chat_service": chat_service,
        "active_project_id": active_project_id,
    }

    route_map = {
        "Dashboard": dashboard.render,
        "My Research Library": library.render,
        "AI Research Chat": research_chat.render,
        "Paper Summarizer": summarizer.render,
        "Paper Comparison": comparison.render,
        "Research Gap Finder": research_gap.render,
        "Saved Research": saved_research.render,
        "Reports & Exports": reports.render,
        "RAG Evaluation": evaluation.render,
        "Settings": settings.render,
    }

    handler = route_map.get(selected_page, dashboard.render)
    handler(ctx)


if __name__ == "__main__":
    main()
