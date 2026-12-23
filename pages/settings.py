"""Settings Page: Local Open-Source LLM, PEFT LoRA, Retrieval, OCR & Persistent Storage Diagnostics."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import get_config
from services.llm_service import adapter_is_present, is_hf_model_cached, read_adapter_base_model
from training.train import detect_hardware_profile


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    doc_service = ctx["doc_service"]
    vector_store = ctx["vector_store"]
    ocr_processor = ctx["ocr_processor"]
    llm_service = ctx["llm_service"]
    active_project_id = ctx["active_project_id"]
    cfg = ctx.get("config") or get_config()
    current_user = ctx.get("current_user") or {}

    st.header("Settings & Local System Diagnostics")
    st.caption(
        "Configure local open-source Qwen + PEFT LoRA inference, offline caching, "
        "cross-encoder reranking, and persistent workspace diagnostics."
    )

    info = llm_service.get_provider_info()
    hw = detect_hardware_profile()
    adapter_ok = adapter_is_present(cfg.lora_adapter_dir)
    adapter_base = read_adapter_base_model(cfg.lora_adapter_dir) if adapter_ok else ""
    readiness_err = llm_service.get_readiness_error() if hasattr(llm_service, "get_readiness_error") else ""

    st.subheader("Local Open-Source LLM Engine")
    s1, s2, s3 = st.columns(3)
    s1.metric("Execution Engine", info.get("mode", "Local PEFT LoRA"))
    s2.metric("Base Model", (info.get("model") or "N/A").split("/")[-1])
    s3.metric("PEFT LoRA Adapter", "Loaded Locally" if adapter_ok else "Not Found Locally")

    if readiness_err:
        st.error(readiness_err)
    elif adapter_ok:
        st.success(
            f"Runtime question answering runs locally using `{info.get('model')}` with PEFT LoRA weights "
            f"from `{cfg.lora_adapter_dir}` (adapter base: `{adapter_base or info.get('model')}`). No external LLM APIs are called."
        )
    else:
        st.warning(
            f"No trained LoRA adapter weights were found at `{cfg.lora_adapter_dir}`. "
            "Run `python -m training.train` to fine-tune the adapter, or enable `Require LoRA Adapter` to block unadapted base-model inference."
        )

    with st.form("local_llm_settings_form"):
        local_model_options = [
            "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
        ]
        cur_local_model = st.session_state.get("runtime_local_model") or cfg.local_llm_model
        if cur_local_model not in local_model_options:
            local_model_options.insert(0, cur_local_model)

        selected_local_model = st.selectbox(
            "Local Base Model (Hugging Face Repo ID or Local Path)",
            options=local_model_options,
            index=local_model_options.index(cur_local_model),
            help="Qwen2.5-0.5B-Instruct runs efficiently on CPU; Qwen2.5-1.5B-Instruct is recommended with CUDA GPUs.",
        )
        custom_local_model = st.text_input(
            "Custom Local Model ID / Directory Override (optional)",
            value="",
            placeholder="Leave blank to use selected model above",
        )

        c1, c2 = st.columns(2)
        with c1:
            offline_only = st.checkbox(
                "Strict Offline Mode (local_files_only=True)",
                value=bool(
                    st.session_state.get("runtime_local_files_only")
                    if st.session_state.get("runtime_local_files_only") is not None
                    else cfg.local_files_only
                ),
                help="Disables network requests to Hugging Face Hub after initial model download.",
            )
            require_adapter = st.checkbox(
                "Require Trained LoRA Adapter Weights",
                value=bool(
                    st.session_state.get("runtime_require_adapter")
                    if st.session_state.get("runtime_require_adapter") is not None
                    else cfg.require_lora_adapter
                ),
                help="Refuse fallback to unadapted base model weights if adapter_model.safetensors is missing.",
            )
        with c2:
            enable_reranker = st.checkbox(
                "Enable Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)",
                value=bool(
                    st.session_state.get("runtime_enable_reranker")
                    if st.session_state.get("runtime_enable_reranker") is not None
                    else cfg.enable_reranker
                ),
                help="Second-stage reranker on top of Hybrid BM25 + ChromaDB RRF results (requires ~90 MB cached model).",
            )
            default_top_k = st.slider(
                "Default Top-K Retrieval Chunks",
                min_value=1,
                max_value=15,
                value=int(db.get_setting("default_top_k", cfg.default_top_k)),
            )

        if st.form_submit_button("Save Settings", type="primary"):
            chosen_local = custom_local_model.strip() or selected_local_model
            st.session_state["runtime_local_model"] = chosen_local
            st.session_state["runtime_local_files_only"] = offline_only
            st.session_state["runtime_require_adapter"] = require_adapter
            st.session_state["runtime_enable_reranker"] = enable_reranker
            db.set_setting("default_top_k", default_top_k)
            st.success("Local LLM and retrieval settings saved.")
            st.rerun()

    st.divider()
    st.subheader("System, Storage & Deployment Diagnostics")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(f"**Training / Hardware Profile:** `{hw['mode']}` ({hw['device_name']})")
        st.markdown(f"**LoRA Adapter Directory:** `{cfg.lora_adapter_dir}` (`{'Present' if adapter_ok else 'Missing'}`)")
        st.markdown(
            f"**Base Model Cache:** `{cfg.local_llm_model}` "
            f"(`{'Cached Locally' if is_hf_model_cached(cfg.local_llm_model) else 'Not Downloaded'}`)"
        )
        st.markdown(
            f"**Embedding Model:** `{cfg.embedding_model}` "
            f"(Cached: `{is_hf_model_cached('sentence-transformers/' + cfg.embedding_model)}`)"
        )
        st.markdown(f"**Chunk Size / Overlap:** `{cfg.chunk_size}` chars / `{cfg.chunk_overlap}` chars")
    with d2:
        if current_user:
            st.markdown(f"**Workspace User:** `{current_user.get('email', '')}` (`user_{current_user.get('user_id', '')}`)")
        st.markdown(f"**Workspace Data Root:** `{cfg.data_dir}`")
        st.markdown(f"**SQLite Database:** `{cfg.db_path}`")
        st.markdown(f"**ChromaDB Collection:** `{cfg.chroma_dir}` (`{cfg.chroma_collection}`, `{vector_store.count()}` chunks)")
        tess_ok = ocr_processor.is_available()
        tess_path = ocr_processor.resolve_cmd() if hasattr(ocr_processor, "resolve_cmd") else cfg.tesseract_cmd
        st.markdown(
            f"**Tesseract OCR:** `{'Detected (' + (tess_path or 'PATH') + ')' if tess_ok else 'Not Detected'}`"
        )

    st.info(
        "Persistence & Hosting Notice: On local PCs or mounted Docker/Hugging Face Spaces volumes "
        "(configured via `SCHOLARSYNC_DATA_DIR`), SQLite databases, uploaded PDFs, and ChromaDB persist across restarts. "
        "On ephemeral platforms like Streamlit Community Cloud (1 GB RAM, no persistent disk), local files reset on container restart "
        "and local Qwen weights require >= 4 GB RAM."
    )

    st.divider()
    st.subheader("Library Maintenance")
    st.caption(
        "Re-run text extraction, Unicode/math normalization, and metadata parsing across "
        "all uploaded PDFs to update cached SQLite records and ChromaDB chunks."
    )
    if st.button("Re-index & Refresh All Metadata", type="secondary", key="settings_reindex_all"):
        all_docs = db.list_documents(project_id=active_project_id)
        if not all_docs:
            st.info("No documents found in the active project scope.")
        else:
            bar = st.progress(0.0, text="Refreshing metadata and re-indexing...")
            results = doc_service.reprocess_all_documents(
                project_id=active_project_id,
                progress_cb=lambda msg, pct: bar.progress(pct, text=msg),
            )
            ok_cnt = sum(1 for r in results if r.get("status") == "indexed")
            err_cnt = len(results) - ok_cnt
            st.success(f"Refreshed {ok_cnt} document(s)" + (f" ({err_cnt} failed)" if err_cnt else "") + ".")
