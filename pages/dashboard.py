"""Module 1: ScholarSync AI Landing Dashboard."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from components.cards import render_feature_card, render_hero_banner, render_metric_card


def _navigate_to(page_key: str) -> None:
    st.session_state["nav_page"] = page_key
    st.rerun()


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    active_project_id = ctx["active_project_id"]

    render_hero_banner(
        "ScholarSync AI",
        "Autonomous Research Paper Assistant Using Retrieval-Augmented Generation (RAG). "
        "Upload academic PDFs, query across papers with page-verified citations, summarize sections, "
        "compare methodologies, surface potential research gaps, and evaluate retrieval quality.",
    )

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        if st.button("Upload Research Papers", type="primary", use_container_width=True):
            _navigate_to("My Research Library")
    with row1_c2:
        if st.button("Open Research Chat", use_container_width=True):
            _navigate_to("AI Research Chat")

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        if st.button("Compare Papers", use_container_width=True):
            _navigate_to("Paper Comparison")
    with row2_c2:
        if st.button("Find Research Gaps", use_container_width=True):
            _navigate_to("Research Gap Finder")

    st.write("")
    stats = db.get_dashboard_stats()
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card(
            "Uploaded Papers",
            stats["total_documents"],
            f"{stats['indexed_documents']} indexed in vector DB",
        )
    with m2:
        render_metric_card(
            "Research Projects",
            stats["total_projects"],
            "Organized workspaces",
        )
    with m3:
        render_metric_card(
            "Questions Asked",
            stats["total_questions"],
            "Grounded RAG queries",
        )
    with m4:
        render_metric_card(
            "Saved Insights",
            stats["total_bookmarks"] + stats["total_passages"],
            f"{stats['total_bookmarks']} bookmarks · {stats['total_passages']} passages",
        )

    # Global Quick Search
    st.subheader("Quick Workspace Search")
    q = st.text_input(
        "Search papers, titles, authors, or past conversations",
        placeholder="e.g., transformer, attention, dataset, BERT...",
        key="dashboard_quick_search",
    )
    if q.strip():
        doc_hits = db.list_documents(project_id=active_project_id, search_query=q)
        chat_hits = db.list_chat_sessions(project_id=active_project_id, search_query=q)
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown(f"**Matching Documents ({len(doc_hits)})**")
            if doc_hits:
                for d in doc_hits[:5]:
                    st.markdown(f"- `{d['original_filename']}` — {d.get('title') or 'No title'} ({d['status']})")
            else:
                st.caption("No matching documents.")
        with sc2:
            st.markdown(f"**Matching Conversations ({len(chat_hits)})**")
            if chat_hits:
                for c in chat_hits[:5]:
                    st.markdown(f"- **{c['title']}** ({c.get('message_count', 0)} messages)")
            else:
                st.caption("No matching conversations.")

    st.divider()

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("Recent Uploaded Documents")
        recent_docs = db.list_documents(project_id=active_project_id)[:6]
        if not recent_docs:
            st.info("No research papers uploaded yet. Click 'Upload Research Papers' above to get started.")
        else:
            for d in recent_docs:
                fname = d["original_filename"]
                fname_esc = html.escape(fname)
                title_html = (
                    f'<span class="ss-doc-paper-title"><em>{html.escape(d["title"])}</em></span>'
                    if d.get("title")
                    else ""
                )
                proj_esc = html.escape(d.get("project_name") or "General")
                status_esc = html.escape(str(d["status"]))
                st.markdown(
                    f"""
                    <div class="ss-card">
                        <span class="ss-doc-filename" title="{fname_esc}">{fname_esc}</span>
                        {title_html}
                        <div style="font-size:0.82rem; opacity:0.85; margin-top:0.2rem;">
                            Project: {proj_esc} &bull;
                            Pages: {d['page_count']} &bull;
                            Chunks: {d['chunk_count']} &bull;
                            Status: <code>{status_esc}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_right:
        st.subheader("Recent Research Activity")
        activities = db.get_recent_activities(limit=8)
        if not activities:
            st.caption("No activity recorded yet.")
        else:
            for act in activities:
                act_action = html.escape(str(act.get("action", "")))
                act_details = html.escape(str(act.get("details", "")))
                act_ts = html.escape(str(act.get("created_at", "")))
                st.markdown(
                    f"- **{act_action}** — {act_details}  \n"
                    f"  <span style='font-size:0.75rem; opacity:0.65;'>{act_ts}</span>",
                    unsafe_allow_html=True,
                )

    st.divider()
    st.subheader("Platform Capabilities")
    c1, c2, c3 = st.columns(3)
    with c1:
        render_feature_card("INGESTION", "PDF + OCR Ingestion", "PyMuPDF page extraction with automatic Tesseract OCR fallback for scanned PDFs.")
        render_feature_card("SYNTHESIS", "Section Summarizer", "Section-wise & overall summaries grounded strictly in document text.")
    with c2:
        render_feature_card("RETRIEVAL", "Hybrid RAG Chat", "BM25 + Sentence-Transformer ChromaDB search with page-verified citations.")
        render_feature_card("COMPARISON", "Cross-Paper Comparison", "Structured methodology, dataset, metric, and finding comparison tables.")
    with c3:
        render_feature_card("VERIFICATION", "Evidence Verification", "Audits claims against retrieved passages and flags unsupported or conflicting items.")
        render_feature_card("EVALUATION", "RAG & LoRA Evaluation", "Measure Precision@K, Recall@K, latency, faithfulness, citation accuracy, and loss curves.")
