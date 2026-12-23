"""Module 5, 6, 7, 11: RAG AI Research Chatbot & Semantic Search Explorer."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

import streamlit as st

from components.citations import render_citations_panel, render_verification_banner
from config import get_config


def _serialize_verification(verification: Any) -> dict[str, Any]:
    if isinstance(verification, dict):
        return verification
    if verification is not None and is_dataclass(verification):
        return asdict(verification)
    return {}


def _serialize_citations(citations: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in citations or []:
        if isinstance(c, dict):
            out.append(c)
        elif is_dataclass(c):
            out.append(asdict(c))
    return out


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    chat_service = ctx["chat_service"]
    retriever = ctx["retriever"]
    llm_service = ctx["llm_service"]
    active_project_id = ctx["active_project_id"]
    cfg = ctx.get("config") or get_config()

    st.header("AI Research Chat & Semantic Search")

    indexed_docs = db.list_documents(project_id=active_project_id, status="indexed")
    if not indexed_docs:
        st.warning(
            "No indexed research papers found in the current scope. "
            "Upload and index PDFs in 'My Research Library' first."
        )
        return

    doc_label_to_id = {
        f"{d['original_filename']} ({d['page_count']}p)": d["id"] for d in indexed_docs
    }

    # Scope & Retrieval Settings Bar
    with st.expander("Document Scope & Retrieval Parameters", expanded=True):
        sc1, sc2, sc3 = st.columns([2.0, 1.0, 1.1])
        with sc1:
            selected_labels = st.multiselect(
                "Select Research Papers to Query (leave empty for all in current project)",
                options=list(doc_label_to_id.keys()),
                default=list(doc_label_to_id.keys()),
                key="chat_doc_multiselect",
            )
            selected_doc_ids = [doc_label_to_id[lbl] for lbl in selected_labels] or [
                d["id"] for d in indexed_docs
            ]
        with sc2:
            top_k = st.slider(
                "Top-K Retrieved Chunks",
                min_value=1,
                max_value=15,
                value=int(db.get_setting("default_top_k", cfg.default_top_k)),
                key="chat_top_k",
            )
        with sc3:
            retrieval_mode_label = st.selectbox(
                "Retrieval Mode",
                options=["Hybrid (BM25 + Vector RRF)", "Semantic Vector Only"],
                index=0,
                key="chat_retrieval_mode",
            )
            retrieval_mode = "hybrid" if "Hybrid" in retrieval_mode_label else "dense"
            use_reranker = st.checkbox(
                "Cross-Encoder Reranking",
                value=bool(
                    st.session_state.get("runtime_enable_reranker")
                    if st.session_state.get("runtime_enable_reranker") is not None
                    else cfg.enable_reranker
                ),
                key="chat_enable_reranker",
                help="Reranks top candidates using ms-marco-MiniLM-L-6-v2 when available locally.",
            )

    if not llm_service.is_configured():
        err_note = llm_service.get_readiness_error() if hasattr(llm_service, "get_readiness_error") else ""
        st.info(
            (err_note + " ") if err_note else ""
            + "Direct Semantic Search works offline; configure your local model in Settings to generate answers."
        )

    tab_chat, tab_search = st.tabs(["RAG Research Chatbot", "Direct Semantic Search"])

    # ==================================================================
    # TAB 1: Conversational RAG Research Assistant
    # ==================================================================
    with tab_chat:
        sessions = db.list_chat_sessions(project_id=active_project_id)
        if "active_chat_session_id" not in st.session_state:
            if sessions:
                st.session_state["active_chat_session_id"] = sessions[0]["id"]
            else:
                st.session_state["active_chat_session_id"] = db.create_chat_session(
                    title="New Research Chat",
                    project_id=active_project_id,
                    selected_doc_ids=selected_doc_ids,
                )
                sessions = db.list_chat_sessions(project_id=active_project_id)

        # Ensure current session still exists
        session_ids = [s["id"] for s in sessions]
        if st.session_state["active_chat_session_id"] not in session_ids:
            if sessions:
                st.session_state["active_chat_session_id"] = sessions[0]["id"]
            else:
                st.session_state["active_chat_session_id"] = db.create_chat_session(
                    title="New Research Chat",
                    project_id=active_project_id,
                    selected_doc_ids=selected_doc_ids,
                )
                sessions = db.list_chat_sessions(project_id=active_project_id)

        sess_bar1, sess_bar2, sess_bar3, sess_bar4 = st.columns([2.2, 0.9, 0.9, 0.9])
        with sess_bar1:
            sess_options = {f"#{s['id']} — {s['title']} ({s.get('message_count', 0)} msgs)": s["id"] for s in sessions}
            cur_id = st.session_state["active_chat_session_id"]
            cur_label = next((lbl for lbl, sid in sess_options.items() if sid == cur_id), list(sess_options.keys())[0])
            chosen_sess_label = st.selectbox(
                "Conversation Session",
                options=list(sess_options.keys()),
                index=list(sess_options.keys()).index(cur_label),
                key="chat_session_selector",
                label_visibility="collapsed",
            )
            st.session_state["active_chat_session_id"] = sess_options[chosen_sess_label]
        with sess_bar2:
            if st.button("New Chat", use_container_width=True):
                new_id = db.create_chat_session(
                    title="New Research Chat",
                    project_id=active_project_id,
                    selected_doc_ids=selected_doc_ids,
                )
                st.session_state["active_chat_session_id"] = new_id
                st.rerun()
        with sess_bar3:
            if st.button("Clear Chat", use_container_width=True):
                db.clear_chat_messages(st.session_state["active_chat_session_id"])
                st.rerun()
        with sess_bar4:
            if st.button("Delete Chat", use_container_width=True):
                db.delete_chat_session(st.session_state["active_chat_session_id"])
                st.session_state.pop("active_chat_session_id", None)
                st.rerun()

        active_sess_id = st.session_state["active_chat_session_id"]
        messages = db.get_chat_messages(active_sess_id)

        # Render message history
        last_user_q = ""
        for idx, msg in enumerate(messages):
            if msg["role"] == "user":
                last_user_q = msg["content"]
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant"):
                    st.markdown(msg["content"])
                    ver_dict = msg.get("verification") or {}
                    is_insufficient = (
                        str(ver_dict.get("overall_status") or "").strip().lower() == "insufficient evidence"
                    )
                    is_llm_fallback = str(msg.get("content") or "").startswith(
                        "Unable to generate an AI response"
                    )
                    render_verification_banner(ver_dict, key_prefix=f"hist_{msg['id']}")
                    if not is_insufficient or is_llm_fallback:
                        render_citations_panel(
                            msg.get("citations") or [],
                            db=db,
                            project_id=active_project_id,
                            key_prefix=f"hist_{msg['id']}",
                        )
                    if not is_insufficient:
                        if st.button("Bookmark Answer", key=f"bm_btn_{msg['id']}"):
                            chat_service.bookmark_answer(
                                answer=msg["content"],
                                question=last_user_q,
                                citations=msg.get("citations") or [],
                                project_id=active_project_id,
                                session_id=active_sess_id,
                                message_id=msg["id"],
                            )
                            st.toast("Answer bookmarked to Saved Research!")

        user_prompt = st.chat_input("Ask a research question across your selected papers...")
        if user_prompt:
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving relevant passages and generating grounded answer..."):
                    msg_id, rag_ans = chat_service.send_message(
                        session_id=active_sess_id,
                        question=user_prompt,
                        top_k=top_k,
                        document_ids=selected_doc_ids,
                        project_id=active_project_id,
                        retrieval_mode=retrieval_mode,
                        use_reranker=use_reranker,
                    )
                st.markdown(rag_ans.answer)
                st.caption(
                    f"Mode: {retrieval_mode.upper()} | Retrieval latency: {rag_ans.retrieval_latency_ms} ms | Top-K: {top_k}"
                )
                live_ver = _serialize_verification(getattr(rag_ans, "verification", None))
                live_insufficient = (
                    str(live_ver.get("overall_status") or "").strip().lower() == "insufficient evidence"
                )
                live_llm_fallback = not getattr(rag_ans, "llm_success", True)
                render_verification_banner(live_ver, key_prefix=f"live_{msg_id}")
                if not live_insufficient or live_llm_fallback:
                    render_citations_panel(
                        _serialize_citations(getattr(rag_ans, "citations", None)),
                        db=db,
                        project_id=active_project_id,
                        key_prefix=f"live_{msg_id}",
                    )
                st.rerun()

    # ==================================================================
    # TAB 2: Direct Semantic Search
    # ==================================================================
    with tab_search:
        st.caption(
            "Query using Hybrid BM25 + ChromaDB Cosine Vector Search (RRF) or Vector-only mode to "
            "inspect matching passages and page numbers."
        )
        sem_query = st.text_input(
            "Semantic Search Query",
            placeholder="e.g., MS MARCO, tf-idf, BM25, or how does the proposed architecture reduce hallucination?",
            key="semantic_search_input",
        )
        if st.button("Search Passages", type="primary", key="btn_semantic_search"):
            if not sem_query.strip():
                st.warning("Enter a search query.")
            else:
                res = retriever.retrieve(
                    query=sem_query,
                    top_k=top_k,
                    document_ids=selected_doc_ids,
                    project_id=active_project_id,
                    mode=retrieval_mode,
                    use_reranker=use_reranker,
                )
                rerank_tag = " + Cross-Encoder Reranker" if getattr(res, "reranked", False) else ""
                st.success(
                    f"Found {len(res.chunks)} unique passage(s) via {res.retrieval_mode}{rerank_tag} in {res.latency_ms} ms."
                )
                for i, chunk in enumerate(res.chunks, start=1):
                    with st.expander(
                        f"[{i}] {chunk.document_name} — Page {chunk.page_number} | Cosine Similarity: {chunk.similarity:.4f}",
                        expanded=(i <= 3),
                    ):
                        st.write(chunk.text)
                        if st.button(f"Save Passage #{i}", key=f"sem_save_{i}_{chunk.chunk_id}"):
                            db.add_saved_passage(
                                document_id=chunk.document_id,
                                document_name=chunk.document_name,
                                page_number=chunk.page_number,
                                passage_text=chunk.text,
                                note=f"Semantic search: {sem_query}",
                                project_id=active_project_id,
                            )
                            st.toast("Passage saved!")
