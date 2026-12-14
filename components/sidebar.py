"""Sidebar navigation, branding, active project selector, and status indicator."""

from __future__ import annotations

from typing import Any, Optional

import streamlit as st

PAGES = [
    ("Dashboard", "🏠 Dashboard"),
    ("My Research Library", "📚 My Research Library"),
    ("AI Research Chat", "💬 AI Research Chat"),
    ("Paper Summarizer", "📝 Paper Summarizer"),
    ("Paper Comparison", "⚖️ Paper Comparison"),
    ("Research Gap Finder", "🔭 Research Gap Finder"),
    ("Saved Research", "🔖 Saved Research"),
    ("Reports & Exports", "📄 Reports & Exports"),
    ("RAG Evaluation", "📊 RAG Evaluation"),
    ("Settings", "⚙️ Settings"),
]


def render_sidebar(db: Any, llm_configured: bool, tesseract_available: bool) -> tuple[str, Optional[int], str]:
    """
    Render the ScholarSync AI sidebar.

    Returns:
        (selected_page_key, active_project_id_or_None, theme)
    """
    with st.sidebar:
        st.markdown(
            """
            <div class="ss-brand-box">
                <p class="ss-brand-title">ScholarSync AI</p>
                <p class="ss-brand-tag">Autonomous RAG Research Assistant</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation
        if "nav_page" not in st.session_state:
            st.session_state["nav_page"] = "Dashboard"

        labels = [label for _, label in PAGES]
        keys = [k for k, _ in PAGES]
        current_idx = keys.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in keys else 0

        chosen_label = st.radio(
            "Navigation",
            options=labels,
            index=current_idx,
            label_visibility="collapsed",
            key="sidebar_nav_radio",
        )
        selected_page = keys[labels.index(chosen_label)]
        st.session_state["nav_page"] = selected_page

        st.divider()

        # Active Project Filter
        projects = db.list_projects()
        proj_options: list[tuple[Optional[int], str]] = [(None, "All Projects")] + [
            (p["id"], f"{p['name']} ({p.get('document_count', 0)})") for p in projects
        ]
        proj_labels = [lbl for _, lbl in proj_options]
        selected_proj_label = st.selectbox(
            "Active Research Project",
            options=proj_labels,
            index=0,
            key="active_project_select",
        )
        active_project_id = proj_options[proj_labels.index(selected_proj_label)][0]

        # Theme toggle
        saved_theme = db.get_setting("theme", "dark")
        if "ui_theme" not in st.session_state:
            st.session_state["ui_theme"] = saved_theme
        is_dark = st.toggle("Emerald Dark Theme", value=(st.session_state["ui_theme"] == "dark"))
        new_theme = "dark" if is_dark else "light"
        if new_theme != st.session_state["ui_theme"]:
            st.session_state["ui_theme"] = new_theme
            db.set_setting("theme", new_theme)
            st.rerun()

        st.divider()

        # System Readiness Indicators
        st.caption("System Status")
        if llm_configured:
            st.success("LLM Provider: Connected", icon="✅")
        else:
            st.warning("LLM API Key: Not Set (Settings)", icon="⚠️")

        if tesseract_available:
            st.info("OCR Engine: Tesseract ready", icon="🔍")
        else:
            st.caption("OCR Engine: Tesseract not found (digital PDFs work normally)")

    return selected_page, active_project_id, st.session_state["ui_theme"]
