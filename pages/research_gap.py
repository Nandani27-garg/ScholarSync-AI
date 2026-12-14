"""Module 10: Research Gap Finder Engine UI."""

from __future__ import annotations

from typing import Any

import streamlit as st

from core.research_gap_engine import (
    COLLECTION_SCOPE_DISCLAIMER,
    ResearchGapEngine,
    format_gap_analysis_markdown,
)


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    llm_service = ctx["llm_service"]
    active_project_id = ctx["active_project_id"]

    st.header("🔭 Research Gap Finder")
    st.caption(
        "Identify recurring methodologies, repeated datasets/algorithms, author-reported limitations, "
        "and potential underexplored directions within your uploaded collection."
    )
    st.info(COLLECTION_SCOPE_DISCLAIMER)

    docs = db.list_documents(project_id=active_project_id, status="indexed")
    if not docs:
        st.warning("No indexed papers found. Upload and index research PDFs first.")
        return

    doc_map = {f"{d['original_filename']} ({d['page_count']}p)": d for d in docs}
    selected_labels = st.multiselect(
        "Select Papers to Analyze",
        options=list(doc_map.keys()),
        default=list(doc_map.keys()),
    )
    selected_docs = [doc_map[lbl] for lbl in selected_labels]

    if st.button("Analyze Potential Research Gaps", type="primary"):
        if not selected_docs:
            st.error("Select at least one paper.")
        elif not llm_service.is_configured():
            st.error("LLM backend is not configured. Open Settings to configure Local Model or Cloud Fallback.")
        else:
            engine = ResearchGapEngine(llm_service=llm_service)
            with st.spinner("Analyzing methodologies, limitations, and potential gaps..."):
                gap_res = engine.analyze(selected_docs)
            st.session_state["last_gap_result"] = gap_res
            st.session_state["last_gap_docs"] = selected_docs

    gap_res = st.session_state.get("last_gap_result")
    if gap_res:
        if not gap_res.success:
            st.error(gap_res.error_message)
            return

        if gap_res.raw_notes:
            st.markdown(gap_res.raw_notes)
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.subheader("Common Topics")
                for t in gap_res.common_topics:
                    st.markdown(f"- {t}")
            with c2:
                st.subheader("Frequent Methodologies")
                for m in gap_res.frequent_methodologies:
                    st.markdown(f"- {m}")
            with c3:
                st.subheader("Repeated Datasets & Algorithms")
                for d in gap_res.repeated_datasets_algorithms:
                    st.markdown(f"- {d}")

            st.divider()
            st.subheader("Author-Identified Limitations")
            if gap_res.author_limitations:
                for lim in gap_res.author_limitations:
                    st.markdown(
                        f"- **[{lim.get('paper', '')}, {lim.get('page', '')}]** {lim.get('limitation', '')}"
                    )
            else:
                st.caption("No explicit limitations extracted.")

            st.divider()
            st.subheader("Potential Research Gaps (Within Analyzed Collection)")
            if gap_res.potential_gaps:
                for idx, gap in enumerate(gap_res.potential_gaps, start=1):
                    with st.expander(f"Gap {idx}: {gap.get('gap_title', 'Potential Gap')}", expanded=True):
                        st.markdown(f"**Why Potentially Underexplored:** {gap.get('why_underexplored', '')}")
                        st.markdown(f"**Supporting Evidence:** {gap.get('supporting_evidence', '')}")
                        st.markdown(f"**Citations:** `{gap.get('citations', '')}`")
            else:
                st.caption("No specific gaps returned.")

            st.divider()
            st.subheader("Potential Future Directions")
            if gap_res.future_directions:
                for fd in gap_res.future_directions:
                    st.markdown(f"- {fd}")
            else:
                st.caption("No explicit future directions extracted.")

            st.divider()
            st.subheader("Suggested Research Questions")
            if gap_res.suggested_questions:
                for sq in gap_res.suggested_questions:
                    st.markdown(f"- {sq}")
            else:
                st.caption("No research questions generated.")

        st.divider()
        if st.button("🔖 Save to Saved Research", key="save_gap_analysis_btn"):
            papers_label = ", ".join(gap_res.paper_names[:3])
            if len(gap_res.paper_names) > 3:
                papers_label += f" (+{len(gap_res.paper_names) - 3} more)"
            db.add_bookmark(
                question=f"Research Gap Analysis: {papers_label or 'Selected Papers'}",
                answer=format_gap_analysis_markdown(gap_res),
                note="Saved Research Gap Analysis",
                project_id=active_project_id,
            )
            st.success("Research gap analysis saved to Saved Research!")
            st.toast("Saved gap analysis to Saved Research!")
