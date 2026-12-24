"""Settings Page: Hybrid Local LoRA & Cloud Fallback Configuration, OCR & Storage Diagnostics."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import get_config
from services.llm_service import (
    adapter_is_present,
    detect_low_ram_or_cloud_env,
    is_hf_model_cached,
    read_adapter_base_model,
)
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

    st.header("Settings & Hybrid LLM Diagnostics")
    st.caption(
        "Configure Local Open-Source Qwen + PEFT LoRA inference (offline capable) and Cloud Lightweight "
        "Fallback Mode (Hugging Face Inference API for 1 GB RAM Streamlit Community Cloud)."
    )

    info = llm_service.get_provider_info()
    hw = detect_hardware_profile()
    low_ram = detect_low_ram_or_cloud_env()
    adapter_ok = adapter_is_present(cfg.lora_adapter_dir)
    adapter_base = read_adapter_base_model(cfg.lora_adapter_dir) if adapter_ok else ""
    hf_repo = info.get("hf_adapter_repo") or cfg.hf_adapter_repo
    readiness_err = llm_service.get_readiness_error() if hasattr(llm_service, "get_readiness_error") else ""

    st.subheader("Active Hybrid LLM Engine")
    s1, s2, s3 = st.columns(3)
    s1.metric("Resolved Execution Mode", info.get("mode", "Unknown"))
    s2.metric("Active Model", (info.get("model") or "N/A").split("/")[-1])
    s3.metric(
        "Fine-Tuned LoRA Adapter",
        "Loaded Locally" if adapter_ok else f"HF Hub ({hf_repo.split('/')[-1]})",
    )
    if hf_repo:
        st.caption(f"Fine-Tuned Adapter Artifact: [`{hf_repo}`](https://huggingface.co/{hf_repo})")

    if readiness_err:
        st.error(readiness_err)
    elif info.get("provider") == "gemini":
        st.info(
            f"Cloud Fallback Mode (Gemini) active using `{info.get('model')}` via `google-genai` "
            "to power RAG QA, summaries, and comparisons reliably within Streamlit Cloud's 1 GB RAM limit."
        )
    elif low_ram or info.get("provider") == "hf_cloud":
        st.info(
            "Cloud Lightweight Fallback Mode (Hugging Face) active: queries route via Hugging Face "
            "Inference API / custom endpoint to keep Streamlit Cloud memory well under 1 GB RAM."
        )
    elif adapter_ok:
        st.success(
            f"Local Fine-Tuned Mode active using `{info.get('model')}` with PEFT LoRA weights from "
            f"`{cfg.lora_adapter_dir}` (adapter base: `{adapter_base or info.get('model')}`)."
        )

    with st.form("hybrid_llm_settings_form"):
        mode_choices = [
            ("auto", "Auto (Hybrid: Local LoRA on PC / Cloud Fallback on Streamlit Cloud)"),
            ("local", "Local Fine-Tuned Mode (Offline Open-Source Qwen + PEFT LoRA)"),
            ("cloud", "Cloud Lightweight Fallback Mode (Hugging Face Inference API)"),
        ]
        mode_keys = [m[0] for m in mode_choices]
        mode_labels = [m[1] for m in mode_choices]
        cur_mode = (st.session_state.get("runtime_llm_mode") or cfg.llm_mode or "auto").lower()
        if cur_mode not in mode_keys:
            cur_mode = "auto"

        selected_mode_label = st.selectbox(
            "Execution Mode",
            options=mode_labels,
            index=mode_keys.index(cur_mode),
        )
        selected_mode = mode_keys[mode_labels.index(selected_mode_label)]

        st.markdown("#### Local Open-Source Model Settings")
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
            help="Qwen2.5-0.5B-Instruct runs cleanly on CPU; Qwen2.5-1.5B-Instruct is recommended with CUDA GPUs.",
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
            )
            require_adapter = st.checkbox(
                "Require Trained LoRA Adapter Weights (Local Mode)",
                value=bool(
                    st.session_state.get("runtime_require_adapter")
                    if st.session_state.get("runtime_require_adapter") is not None
                    else cfg.require_lora_adapter
                ),
            )
        with c2:
            enable_reranker = st.checkbox(
                "Enable Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)",
                value=bool(
                    st.session_state.get("runtime_enable_reranker")
                    if st.session_state.get("runtime_enable_reranker") is not None
                    else cfg.enable_reranker
                ),
            )
            default_top_k = st.slider(
                "Default Top-K Retrieval Chunks",
                min_value=1,
                max_value=15,
                value=int(db.get_setting("default_top_k", cfg.default_top_k)),
            )

        st.markdown("#### Cloud Lightweight Fallback (Streamlit Community Cloud Safe)")
        if getattr(cfg, "gemini_api_key", "") and not st.session_state.get("runtime_gemini_api_key"):
            st.caption("GEMINI_API_KEY detected automatically from st.secrets / environment (primary cloud fallback).")
        gemini_key_input = st.text_input(
            "Gemini API Key (GEMINI_API_KEY — primary cloud fallback, optional override)",
            value=st.session_state.get("runtime_gemini_api_key", "") or "",
            type="password",
            placeholder="Leave blank to use GEMINI_API_KEY from st.secrets or .env",
        )
        gemini_model_options = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3.5-flash"]
        cur_gemini_model = st.session_state.get("runtime_gemini_model") or getattr(cfg, "gemini_model", "gemini-3.5-flash-lite")
        if cur_gemini_model not in gemini_model_options:
            gemini_model_options.insert(0, cur_gemini_model)
        gemini_model_input = st.selectbox(
            "Primary Cloud Gemini Model",
            options=gemini_model_options,
            index=gemini_model_options.index(cur_gemini_model),
        )

        if cfg.hf_token and not st.session_state.get("runtime_hf_token"):
            st.caption("HF_TOKEN detected automatically from st.secrets / environment (secondary cloud option).")
        hf_token_input = st.text_input(
            "Hugging Face API Token (HF_TOKEN — optional secondary override)",
            value=st.session_state.get("runtime_hf_token", "") or "",
            type="password",
            placeholder="Leave blank to use HF_TOKEN from st.secrets or .env",
        )
        hf_adapter_repo_input = st.text_input(
            "Fine-Tuned HF Adapter Repo ID",
            value=st.session_state.get("runtime_hf_adapter_repo") or cfg.hf_adapter_repo,
            placeholder="nandani27/scholarsync-qwen-lora",
        )
        hf_model_input = st.text_input(
            "Secondary Cloud HF Inference Model",
            value=st.session_state.get("runtime_hf_model") or cfg.hf_inference_model,
        )
        hf_endpoint_input = st.text_input(
            "Custom HF Inference Endpoint URL (optional)",
            value=st.session_state.get("runtime_hf_endpoint") or cfg.hf_inference_endpoint,
            placeholder="https://...",
        )

        if st.form_submit_button("Save Settings", type="primary"):
            chosen_local = custom_local_model.strip() or selected_local_model
            st.session_state["runtime_llm_mode"] = selected_mode
            st.session_state["runtime_local_model"] = chosen_local
            st.session_state["runtime_local_files_only"] = offline_only
            st.session_state["runtime_require_adapter"] = require_adapter
            st.session_state["runtime_enable_reranker"] = enable_reranker
            if gemini_key_input.strip():
                st.session_state["runtime_gemini_api_key"] = gemini_key_input.strip()
            else:
                st.session_state.pop("runtime_gemini_api_key", None)
            st.session_state["runtime_gemini_model"] = gemini_model_input
            if hf_token_input.strip():
                st.session_state["runtime_hf_token"] = hf_token_input.strip()
            else:
                st.session_state.pop("runtime_hf_token", None)
            st.session_state["runtime_hf_adapter_repo"] = hf_adapter_repo_input.strip() or cfg.hf_adapter_repo
            st.session_state["runtime_hf_model"] = hf_model_input.strip() or cfg.hf_inference_model
            st.session_state["runtime_hf_endpoint"] = hf_endpoint_input.strip()
            db.set_setting("default_top_k", default_top_k)
            st.success("Hybrid LLM and retrieval settings saved.")
            st.rerun()

    st.divider()
    st.subheader("System, Storage & Deployment Diagnostics")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(f"**Training / Hardware Profile:** `{hw['mode']}` ({hw['device_name']})")
        st.markdown(f"**Local LoRA Adapter Directory:** `{cfg.lora_adapter_dir}` (`{'Present' if adapter_ok else 'Missing'}`)")
        st.markdown(f"**HF Fine-Tuned Adapter Repo:** [`{hf_repo}`](https://huggingface.co/{hf_repo})")
        st.markdown(
            f"**Base Model Cache:** `{cfg.local_llm_model}` "
            f"(`{'Cached Locally' if is_hf_model_cached(cfg.local_llm_model) else 'Not Downloaded'}`)"
        )
        st.markdown(
            f"**Embedding Model:** `{cfg.embedding_model}` "
            f"(Cached: `{is_hf_model_cached('sentence-transformers/' + cfg.embedding_model)}`)"
        )
    with d2:
        if current_user:
            st.markdown(f"**Workspace User:** `{current_user.get('email', '')}` (`user_{current_user.get('user_id', '')}`)")
        st.markdown(f"**Workspace Data Root:** `{cfg.data_dir}`")
        db_summary = db.get_backend_summary() if hasattr(db, "get_backend_summary") else f"SQLite ({cfg.db_path})"
        vs_summary = (
            vector_store.get_backend_summary()
            if hasattr(vector_store, "get_backend_summary")
            else f"ChromaDB ({cfg.chroma_dir})"
        )
        st.markdown(f"**Database Backend:** `{db_summary}`")
        st.markdown(
            f"**Vector Store Backend:** `{vs_summary}` "
            f"(Collection: `{cfg.chroma_collection}`, `{vector_store.count()}` chunks)"
        )
        tess_ok = ocr_processor.is_available()
        tess_path = ocr_processor.resolve_cmd() if hasattr(ocr_processor, "resolve_cmd") else cfg.tesseract_cmd
        st.markdown(
            f"**Tesseract OCR:** `{'Detected (' + (tess_path or 'PATH') + ')' if tess_ok else 'Not Detected'}`"
        )

    if getattr(db, "backend", "sqlite") == "postgres":
        st.success(
            "Persistent Cloud Storage active: user accounts, workspace metadata, and vector embeddings "
            "persist in remote PostgreSQL / pgvector across Streamlit Community Cloud restarts."
        )
    else:
        st.info(
            "Storage & Deployment Note: Local SQLite + ChromaDB fallback is active. On local PCs or mounted "
            "volumes (`SCHOLARSYNC_DATA_DIR`), data persists across restarts. For persistent storage on Streamlit "
            "Community Cloud, configure `DATABASE_URL` (Supabase Postgres) and `VECTOR_STORE_BACKEND=pgvector` "
            "in `st.secrets`."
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
