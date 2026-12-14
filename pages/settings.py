"""Settings Page: API Configuration, Model Parameters, OCR & Storage Diagnostics."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import get_config


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    doc_service = ctx["doc_service"]
    vector_store = ctx["vector_store"]
    ocr_processor = ctx["ocr_processor"]
    active_project_id = ctx["active_project_id"]
    cfg = ctx.get("config") or get_config()
    current_user = ctx.get("current_user") or {}

    st.header("⚙️ Settings & Diagnostics")
    st.caption("Configure LLM credentials for this session, retrieval defaults, and inspect system readiness.")

    st.subheader("LLM Provider Configuration (Gemini Primary)")
    st.info(
        "API keys entered here are held only in memory for your active session (never logged or saved to SQLite). "
        "For persistent setup, copy `.env.example` to `.env` and set `GEMINI_API_KEY`."
    )

    with st.form("llm_settings_form"):
        session_key = st.text_input(
            "Runtime Gemini API Key (optional override)",
            value=st.session_state.get("runtime_gemini_api_key", ""),
            type="password",
            placeholder="AIza...",
        )
        model_options = [
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.5-pro",
        ]
        cur_model = st.session_state.get("runtime_gemini_model") or cfg.gemini_model
        if cur_model not in model_options:
            model_options.insert(0, cur_model)
        selected_model = st.selectbox(
            "Gemini Model",
            options=model_options,
            index=model_options.index(cur_model),
        )
        default_top_k = st.slider(
            "Default Top-K Retrieval Chunks",
            min_value=1,
            max_value=15,
            value=int(db.get_setting("default_top_k", cfg.default_top_k)),
        )
        if st.form_submit_button("Save Settings", type="primary"):
            st.session_state["runtime_gemini_api_key"] = session_key.strip()
            st.session_state["runtime_gemini_model"] = selected_model
            db.set_setting("default_top_k", default_top_k)
            st.success("Settings updated!")
            st.rerun()

    st.divider()
    st.subheader("System & Pipeline Diagnostics")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(f"**Embedding Model:** `{cfg.embedding_model}`")
        st.markdown(f"**Chunk Size / Overlap:** `{cfg.chunk_size}` chars / `{cfg.chunk_overlap}` chars")
        st.markdown(f"**Max Upload Size:** `{cfg.max_upload_mb} MB`")
        st.markdown(f"**Vector Store Chunks:** `{vector_store.count()}` stored in ChromaDB")
    with d2:
        if current_user:
            st.markdown(f"**Workspace User:** `{current_user.get('email', '')}` (`user_{current_user.get('user_id', '')}`)")
        st.markdown(f"**SQLite Database:** `{cfg.db_path}`")
        st.markdown(f"**ChromaDB Directory:** `{cfg.chroma_dir}` (`{cfg.chroma_collection}`)")
        tess_ok = ocr_processor.is_available()
        tess_path = ocr_processor.resolve_cmd() if hasattr(ocr_processor, "resolve_cmd") else cfg.tesseract_cmd
        st.markdown(
            f"**Tesseract OCR:** {'Detected (`' + (tess_path or 'PATH') + '`)' if tess_ok else 'Not detected'}"
        )
        if not tess_ok:
            st.caption(
                "Digital PDFs extract cleanly without Tesseract. To OCR scanned image-only PDFs, "
                "install Tesseract OCR and set TESSERACT_CMD in `.env`."
            )

    st.divider()
    st.subheader("Library Maintenance")
    st.caption(
        "Re-run text extraction, Unicode/math normalization, and universal metadata extraction across "
        "all uploaded PDFs to update cached SQLite metadata and ChromaDB chunks."
    )
    if st.button("🔄 Re-index & Refresh All Metadata", type="secondary", key="settings_reindex_all"):
        all_docs = db.list_documents(project_id=active_project_id)
        if not all_docs:
            st.info("No documents found in the active project scope.")
        else:
            bar = st.progress(0.0, text="Refreshing metadata & re-indexing...")
            results = doc_service.reprocess_all_documents(
                project_id=active_project_id,
                progress_cb=lambda msg, pct: bar.progress(pct, text=msg),
            )
            ok_cnt = sum(1 for r in results if r.get("status") == "indexed")
            err_cnt = len(results) - ok_cnt
            st.success(f"Refreshed {ok_cnt} document(s)" + (f" ({err_cnt} failed)" if err_cnt else "") + ".")
