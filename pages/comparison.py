"""Module 9: Cross-Paper Comparison Engine."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from core.comparison_engine import ComparisonEngine, format_comparison_markdown
from services.export_service import ExportService


def _render_wrapped_comparison_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    headers = list(rows[0].keys())
    num_paper_cols = max(1, len(headers) - 1)
    dim_width = "18%"
    paper_width = f"{82 / num_paper_cols:.2f}%"

    colgroup = f'<col style="width:{dim_width};">' + "".join(
        f'<col style="width:{paper_width};">' for _ in headers[1:]
    )
    thead_cells = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)

    body_rows = []
    for row in rows:
        tds = []
        for idx, h in enumerate(headers):
            val_html = html.escape(str(row.get(h, "Not reported"))).replace("\n", "<br/>")
            cls = ' class="ss-dim-col"' if idx == 0 else ""
            tds.append(f"<td{cls}>{val_html}</td>")
        body_rows.append("<tr>" + "".join(tds) + "</tr>")

    table_html = (
        '<table class="ss-comparison-table">'
        f"<colgroup>{colgroup}</colgroup>"
        f"<thead><tr>{thead_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    llm_service = ctx["llm_service"]
    active_project_id = ctx["active_project_id"]

    st.header("⚖️ Cross-Paper Comparison")
    st.caption(
        "Compare two or more uploaded research papers across objectives, methodologies, algorithms, "
        "datasets, metrics, reported performance, findings, limitations, and future directions."
    )

    docs = db.list_documents(project_id=active_project_id, status="indexed")
    if len(docs) < 2:
        st.warning("Upload and index at least 2 research papers to run a cross-paper comparison.")
        return

    doc_map = {f"{d['original_filename']} ({d['page_count']}p)": d for d in docs}
    selected_labels = st.multiselect(
        "Select 2 or more papers to compare",
        options=list(doc_map.keys()),
        default=list(doc_map.keys())[: min(3, len(doc_map))],
    )
    selected_docs = [doc_map[lbl] for lbl in selected_labels]

    if st.button("Compare Selected Papers", type="primary"):
        if len(selected_docs) < 2:
            st.error("Please select at least 2 papers.")
        elif not llm_service.is_configured():
            st.error("LLM backend is not configured. Open Settings to configure Local Model or Cloud Fallback.")
        else:
            engine = ComparisonEngine(llm_service=llm_service)
            with st.spinner("Extracting comparison dimensions across papers..."):
                comp_res = engine.compare(selected_docs)
            st.session_state["last_comparison_result"] = comp_res
            st.session_state["last_comparison_docs"] = selected_docs

    comp_res = st.session_state.get("last_comparison_result")
    if comp_res:
        if not comp_res.success:
            st.error(comp_res.error_message)
            return

        if comp_res.rows:
            st.subheader("Structured Comparison Matrix")
            _render_wrapped_comparison_table(comp_res.rows)

            csv_bytes = ExportService.comparison_rows_to_csv_bytes(comp_res.rows)
            st.download_button(
                label="⬇️ Download Comparison Table (CSV)",
                data=csv_bytes,
                file_name="scholarsync_comparison.csv",
                mime="text/csv",
            )
        elif comp_res.raw_notes:
            st.markdown(comp_res.raw_notes)

        st.divider()
        st.subheader("Key Similarities")
        if comp_res.similarities:
            for s in comp_res.similarities:
                st.markdown(f"- {s}")
        else:
            st.caption("No explicit similarities summarized.")

        st.divider()
        st.subheader("Key Differences")
        if comp_res.differences:
            for d in comp_res.differences:
                st.markdown(f"- {d}")
        else:
            st.caption("No explicit differences summarized.")

        st.divider()
        if st.button("🔖 Save Comparison to Saved Research", key="save_comparison_btn"):
            papers_label = ", ".join(comp_res.paper_names[:3])
            if len(comp_res.paper_names) > 3:
                papers_label += f" (+{len(comp_res.paper_names) - 3} more)"
            db.add_bookmark(
                question=f"Paper Comparison: {papers_label or 'Selected Papers'}",
                answer=format_comparison_markdown(comp_res),
                note="Saved Paper Comparison",
                project_id=active_project_id,
            )
            st.success("Comparison saved to Saved Research!")
            st.toast("Saved comparison to Saved Research!")
