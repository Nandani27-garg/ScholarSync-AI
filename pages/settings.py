"""Settings Page: Hybrid Local LoRA & Cloud Fallback Configuration, OCR & Storage Diagnostics."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import get_config
from services.llm_service import adapter_is_present, detect_low_ram_or_cloud_env, is_hf_model_cached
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

    st.header("⚙️ Settings & Hybrid LLM Diagnostics")
    st.caption(
        "Configure Local Open-Source LoRA Inference (offline-capable), Cloud Lightweight Fallback "
        "(for low-RAM Streamlit Cloud), retrieval defaults, and inspect pipeline diagnostics."
    )

    info = llm_service.get_provider_info()
    hw = detect_hardware_profile()
    low_ram = detect_low_ram_or_cloud_env()
    adapter_ok = adapter_is_present(cfg.lora_adapter_dir)

    st.subheader("Active Hybrid LLM Engine")
    s1, s2, s3 = st.columns(3)
    s1.metric("Resolved Execution Mode", info.get("mode", "Unknown"))
    s2.metric("Active Model", (info.get("model") or "N/A").split("/")[-1])
    hf_repo = info.get("hf_adapter_repo") or cfg.hf_adapter_repo
    s3.metric(
        "Fine-Tuned LoRA Adapter",
        "Found Locally" if adapter_ok else f"HF Hub ({hf_repo.split('/')[-1]})",
    )
    if hf_repo:
        st.caption(f"🤗 **Fine-Tuned Adapter Artifact:** [`{hf_repo}`](https://huggingface.co/{hf_repo})")

    if low_ram:
        st.info(
            "Low-RAM / Streamlit Cloud environment detected: Auto Hybrid Mode routes inference to "
            "**Cloud Lightweight Fallback Mode** (Hugging Face Inference API) to prevent Out-Of-Memory crashes."
        )
    else:
        st.info(
            "Local compute environment detected: ScholarSync AI runs **Local Fine-Tuned Mode** using "
            "open-source Qwen weights + PEFT LoRA adapters without external API dependencies."
        )

    with st.form("hybrid_llm_settings_form"):
        mode_choices = [
            ("auto", "Auto (Hybrid: Local LoRA on PC / Cloud Fallback on Streamlit Cloud)"),
            ("local", "Local Fine-Tuned Mode (Offline Open-Source LLM + LoRA)"),
            ("cloud", "Cloud Lightweight Fallback Mode (Hugging Face Inference API)"),
            ("gemini", "Optional Legacy Gemini Fallback"),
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
            "Local Base Model (Hugging Face)",
            options=local_model_options,
            index=local_model_options.index(cur_local_model),
            help="Qwen2.5-0.5B-Instruct is optimized for CPU laptops; Qwen2.5-1.5B-Instruct offers higher capacity on GPUs.",
        )
        custom_local_model = st.text_input(
            "Or Custom Local Hugging Face Model ID / Path (optional)",
            value="",
            placeholder="Leave blank to use selected dropdown model",
        )
        offline_only = st.checkbox(
            "Strict Offline Mode (local_files_only=True — use cached weights only)",
            value=bool(
                st.session_state.get("runtime_local_files_only")
                if st.session_state.get("runtime_local_files_only") is not None
                else cfg.local_files_only
            ),
        )

        st.markdown("#### Cloud Lightweight Fallback (Streamlit Community Cloud Safe)")
        if cfg.hf_token and not st.session_state.get("runtime_hf_token"):
            st.caption("✅ `HF_TOKEN` automatically detected from `st.secrets` / environment (no manual re-entry needed).")
        hf_token_input = st.text_input(
            "Hugging Face API Token (HF_TOKEN — optional session override)",
            value=st.session_state.get("runtime_hf_token", "") or "",
            type="password",
            placeholder="Leave blank to use HF_TOKEN from st.secrets / .env",
        )
        hf_adapter_repo_input = st.text_input(
            "Fine-Tuned HF Adapter Repo ID",
            value=st.session_state.get("runtime_hf_adapter_repo") or cfg.hf_adapter_repo,
            placeholder="nandani27/scholarsync-qwen-lora",
        )
        hf_model_input = st.text_input(
            "Cloud Inference Model",
            value=st.session_state.get("runtime_hf_model") or cfg.hf_inference_model,
        )
        hf_endpoint_input = st.text_input(
            "Custom Inference Endpoint URL (optional)",
            value=st.session_state.get("runtime_hf_endpoint") or cfg.hf_inference_endpoint,
            placeholder="https://...",
        )

        with st.expander("Optional Legacy External API Fallback (Gemini)", expanded=False):
            gemini_key_input = st.text_input(
                "Gemini API Key (optional legacy fallback)",
                value=st.session_state.get("runtime_gemini_api_key", ""),
                type="password",
                placeholder="AIza...",
            )
            gemini_model_input = st.text_input(
                "Gemini Model",
                value=st.session_state.get("runtime_gemini_model") or cfg.gemini_model,
            )

        default_top_k = st.slider(
            "Default Top-K Retrieval Chunks",
            min_value=1,
            max_value=15,
            value=int(db.get_setting("default_top_k", cfg.default_top_k)),
        )

        if st.form_submit_button("Save Settings", type="primary"):
            chosen_local = custom_local_model.strip() or selected_local_model
            st.session_state["runtime_llm_mode"] = selected_mode
            st.session_state["runtime_local_model"] = chosen_local
            st.session_state["runtime_local_files_only"] = offline_only
            if hf_token_input.strip():
                st.session_state["runtime_hf_token"] = hf_token_input.strip()
            else:
                st.session_state.pop("runtime_hf_token", None)
            st.session_state["runtime_hf_adapter_repo"] = hf_adapter_repo_input.strip() or cfg.hf_adapter_repo
            st.session_state["runtime_hf_model"] = hf_model_input.strip() or cfg.hf_inference_model
            st.session_state["runtime_hf_endpoint"] = hf_endpoint_input.strip()
            st.session_state["runtime_gemini_api_key"] = gemini_key_input.strip()
            st.session_state["runtime_gemini_model"] = gemini_model_input.strip() or cfg.gemini_model
            db.set_setting("default_top_k", default_top_k)
            st.success("Hybrid LLM & retrieval settings updated!")
            st.rerun()

    st.divider()
    st.subheader("System & Pipeline Diagnostics")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(f"**Hardware Acceleration:** `{hw['mode']}` ({hw['device_name']})")
        st.markdown(f"**Local LoRA Adapter Path:** `{cfg.lora_adapter_dir}` ({'Ready' if adapter_ok else 'Missing'})")
        st.markdown(f"**HF Fine-Tuned Adapter Repo:** [`{hf_repo}`](https://huggingface.co/{hf_repo})")
        st.markdown(
            f"**Local Base Model Cached:** `{info.get('model') if info.get('provider') == 'local' else cfg.local_llm_model}` "
            f"({'Cached' if is_hf_model_cached(cfg.local_llm_model) else 'Not downloaded'})"
        )
        st.markdown(f"**Embedding Model:** `{cfg.embedding_model}` (Offline cached: `{is_hf_model_cached('sentence-transformers/' + cfg.embedding_model)}`)")
        st.markdown(f"**Chunk Size / Overlap:** `{cfg.chunk_size}` chars / `{cfg.chunk_overlap}` chars")
    with d2:
        if current_user:
            st.markdown(f"**Workspace User:** `{current_user.get('email', '')}` (`user_{current_user.get('user_id', '')}`)")
        st.markdown(f"**SQLite Database:** `{cfg.db_path}`")
        st.markdown(f"**ChromaDB Directory:** `{cfg.chroma_dir}` (`{cfg.chroma_collection}`)")
        st.markdown(f"**Vector Store Chunks:** `{vector_store.count()}` stored in ChromaDB")
        tess_ok = ocr_processor.is_available()
        tess_path = ocr_processor.resolve_cmd() if hasattr(ocr_processor, "resolve_cmd") else cfg.tesseract_cmd
        st.markdown(
            f"**Tesseract OCR:** {'Detected (`' + (tess_path or 'PATH') + '`)' if tess_ok else 'Not detected'}"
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
