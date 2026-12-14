"""Module 13: Saved Research — Chat History, Bookmarks, and Saved Passages."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.citations import render_citations_panel


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    active_project_id = ctx["active_project_id"]

    st.header("🔖 Saved Research")
    st.caption("Browse and search conversation history, bookmarked AI answers, and saved source passages.")

    search_q = st.text_input(
        "Search saved conversations, bookmarks, and passages",
        placeholder="Filter by keyword, question, paper name, or note...",
        key="saved_research_search",
    )

    t_chats, t_bookmarks, t_passages = st.tabs(
        ["💬 Conversations", "🔖 Bookmarks", "📌 Saved Passages"]
    )

    with t_chats:
        sessions = db.list_chat_sessions(project_id=active_project_id, search_query=search_q)
        if not sessions:
            st.info("No saved chat sessions match your filter.")
        for s in sessions:
            with st.expander(
                f"#{s['id']} — {s['title']} ({s.get('message_count', 0)} messages · {s['updated_at']})",
                expanded=False,
            ):
                b1, b2 = st.columns([1, 1])
                with b1:
                    if st.button("Open in AI Research Chat", key=f"open_sess_{s['id']}"):
                        st.session_state["active_chat_session_id"] = s["id"]
                        st.session_state["nav_page"] = "AI Research Chat"
                        st.rerun()
                with b2:
                    if st.button("Delete Session", key=f"del_sess_{s['id']}"):
                        db.delete_chat_session(s["id"])
                        st.rerun()

                msgs = db.get_chat_messages(s["id"])
                for m in msgs:
                    role_lbl = "Researcher" if m["role"] == "user" else "ScholarSync AI"
                    st.markdown(f"**{role_lbl}:** {m['content']}")

    with t_bookmarks:
        bookmarks = db.list_bookmarks(project_id=active_project_id, search_query=search_q)
        if not bookmarks:
            st.info(
                "No bookmarked answers, summaries, comparisons, or gap analyses yet. Bookmark answers in AI Research Chat, "
                "save summaries in Paper Summarizer, save comparisons in Paper Comparison, or save gap analyses in Research Gap Finder."
            )
        for bm in bookmarks:
            title = bm.get("question") or f"Bookmark #{bm['id']}"
            note_val = bm.get("note") or ""
            if note_val == "Saved Paper Summary":
                badge = " · [Summary]"
            elif note_val == "Saved Paper Comparison":
                badge = " · [Comparison]"
            elif note_val == "Saved Research Gap Analysis":
                badge = " · [Gap Analysis]"
            else:
                badge = ""
            with st.expander(f"🔖 {title[:90]}{badge} ({bm['created_at']})", expanded=False):
                if bm.get("question"):
                    st.markdown(f"**Title / Question:** {bm['question']}")
                st.markdown(bm["answer"])
                render_citations_panel(bm.get("citations") or [], key_prefix=f"bm_{bm['id']}")
                if st.button("Remove Bookmark", key=f"del_bm_{bm['id']}"):
                    db.delete_bookmark(bm["id"])
                    st.rerun()

    with t_passages:
        passages = db.list_saved_passages(project_id=active_project_id, search_query=search_q)
        if not passages:
            st.info("No saved passages yet. Save passages from Semantic Search or Chat citations.")
        for p in passages:
            with st.expander(
                f"📌 {p['document_name']} — Page {p['page_number']} ({p['created_at']})",
                expanded=False,
            ):
                if p.get("note"):
                    st.caption(f"Note: {p['note']}")
                st.write(p["passage_text"])
                if st.button("Delete Passage", key=f"del_pass_{p['id']}"):
                    db.delete_saved_passage(p["id"])
                    st.rerun()
