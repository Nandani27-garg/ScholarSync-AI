"""ScholarSync AI — Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from components.sidebar import render_sidebar
from components.styles import inject_custom_css
from config import get_config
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
    page_title="ScholarSync AI — Research Paper Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _get_shared_resources():
    cfg = get_config()
    db = DatabaseManager(cfg.db_path)
    embedding_manager = EmbeddingManager(cfg.embedding_model)
    vector_store = VectorStore(persist_dir=cfg.chroma_dir, collection_name=cfg.chroma_collection)
    ocr_processor = OCRProcessor()
    return cfg, db, embedding_manager, vector_store, ocr_processor


def main() -> None:
    _, db, embedding_manager, vector_store, ocr_processor = _get_shared_resources()
    cfg = get_config()

    runtime_key = st.session_state.get("runtime_gemini_api_key", "")
    runtime_model = st.session_state.get("runtime_gemini_model", "")
    llm_service = LLMService(
        config=cfg,
        runtime_api_key=runtime_key or None,
        runtime_model=runtime_model or None,
    )

    retriever = SemanticRetriever(embedding_manager=embedding_manager, vector_store=vector_store)
    rag_pipeline = RAGPipeline(retriever=retriever, llm_service=llm_service, db=db)
    doc_service = DocumentService(
        db=db,
        config=cfg,
        embedding_manager=embedding_manager,
        vector_store=vector_store,
        llm_service=llm_service,
    )
    chat_service = ChatService(db=db, rag_pipeline=rag_pipeline)

    selected_page, active_project_id, theme = render_sidebar(
        db=db,
        llm_configured=llm_service.is_configured(),
        tesseract_available=ocr_processor.is_available(),
    )
    inject_custom_css(theme=theme)

    ctx = {
        "config": cfg,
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
