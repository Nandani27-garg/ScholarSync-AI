"""Module 14: Report Generation and PDF / DOCX / CSV Exports."""

from __future__ import annotations

from typing import Any

import streamlit as st

from core.comparison_engine import ComparisonEngine
from core.research_gap_engine import ResearchGapEngine
from core.summarizer import PaperSummarizer
from services.export_service import ExportService
from services.report_service import ReportService


def _render_download_buttons(report, base_filename: str, csv_rows=None) -> None:
    st.success(f"Report ready: **{report.title}**")
    if report.disclaimer:
        st.warning(report.disclaimer)

    with st.expander("Preview Report Content", expanded=False):
        for heading, content in report.sections:
            st.markdown(f"## {heading}")
            st.markdown(content)
        if report.references:
            st.markdown("## References")
            for ref in report.references:
                st.markdown(f"- {ref}")

    pdf_bytes = ExportService.to_pdf_bytes(report)
    docx_bytes = ExportService.to_docx_bytes(report)

    cols = st.columns(3 if csv_rows else 2)
    with cols[0]:
        st.download_button(
            "⬇️ Download PDF",
            data=pdf_bytes,
            file_name=f"{base_filename}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with cols[1]:
        st.download_button(
            "⬇️ Download DOCX",
            data=docx_bytes,
            file_name=f"{base_filename}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
    if csv_rows:
        with cols[2]:
            csv_bytes = ExportService.comparison_rows_to_csv_bytes(csv_rows)
            st.download_button(
                "⬇️ Download CSV",
                data=csv_bytes,
                file_name=f"{base_filename}.csv",
                mime="text/csv",
                use_container_width=True,
            )


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    llm_service = ctx["llm_service"]
    active_project_id = ctx["active_project_id"]

    st.header("📄 Reports & Exports")
    st.caption(
        "Generate and export Paper Summaries, Literature Review Drafts, Cross-Paper Comparisons, "
        "Research Gap Reports, and Cited Q&A Reports in PDF, DOCX, and CSV formats."
    )

    projects = db.list_projects()
    proj_name = "All Projects"
    if active_project_id is not None:
        p = db.get_project(active_project_id)
        if p:
            proj_name = p["name"]

    docs = db.list_documents(project_id=active_project_id, status="indexed")
    report_service = ReportService(llm_service=llm_service)

    report_type = st.selectbox(
        "Select Report Type",
        options=[
            "Literature Review Draft",
            "Paper Summary Report",
            "Cross-Paper Comparison Report",
            "Research Gap Report",
            "Cited Q&A Session Report",
        ],
    )

    if report_type == "Cited Q&A Session Report":
        sessions = db.list_chat_sessions(project_id=active_project_id)
        if not sessions:
            st.info("No chat sessions available to export yet.")
            return
        sess_map = {f"#{s['id']} — {s['title']} ({s.get('message_count', 0)} msgs)": s for s in sessions}
        sel = st.selectbox("Choose Chat Session", options=list(sess_map.keys()))
        sess = sess_map[sel]
        if st.button("Build Cited Q&A Report", type="primary"):
            msgs = db.get_chat_messages(sess["id"])
            rep = report_service.build_cited_qa_report(
                project_name=proj_name,
                documents=docs,
                messages=msgs,
                session_title=sess["title"],
            )
            st.session_state["export_ready_report"] = ("scholarsync_qa_report", rep, None)

    else:
        if not docs:
            st.warning("No indexed documents found in the selected project.")
            return
        doc_map = {f"{d['original_filename']} ({d['page_count']}p)": d for d in docs}

        if report_type == "Paper Summary Report":
            sel = st.selectbox("Choose Paper", options=list(doc_map.keys()))
            doc = doc_map[sel]
            if st.button("Generate & Prepare Paper Summary Report", type="primary"):
                cached = st.session_state.get(f"summary_res_{doc['id']}")
                if not cached or not cached.success:
                    if not llm_service.is_configured():
                        st.error("LLM backend is not configured. Open Settings to enable Local LoRA or Cloud Fallback.")
                        return
                    with st.spinner("Generating grounded summary..."):
                        cached = PaperSummarizer(llm_service).summarize(
                            document_id=doc["id"],
                            document_name=doc["original_filename"],
                            extracted_text_path=doc.get("extracted_text_path") or "",
                        )
                if cached and cached.success:
                    rep = report_service.build_summary_report(proj_name, [doc], cached)
                    st.session_state["export_ready_report"] = ("scholarsync_paper_summary", rep, None)
                else:
                    st.error(cached.error_message if cached else "Summary failed.")

        elif report_type == "Literature Review Draft":
            sel_labels = st.multiselect(
                "Select Papers to Synthesize",
                options=list(doc_map.keys()),
                default=list(doc_map.keys()),
            )
            topic = st.text_input("Optional Theme / Focus", placeholder="e.g., Evaluation metrics and hallucination mitigation")
            if st.button("Generate Literature Review Draft", type="primary"):
                sel_docs = [doc_map[lbl] for lbl in sel_labels]
                if not llm_service.is_configured():
                    st.error("LLM backend is not configured. Open Settings to enable Local LoRA or Cloud Fallback.")
                else:
                    with st.spinner("Drafting grounded literature review..."):
                        rep, err = report_service.generate_literature_review_draft(
                            project_name=proj_name,
                            documents=sel_docs,
                            topic_focus=topic,
                        )
                    if err:
                        st.error(err)
                    elif rep:
                        st.session_state["export_ready_report"] = ("scholarsync_literature_review_draft", rep, None)

        elif report_type == "Cross-Paper Comparison Report":
            sel_labels = st.multiselect(
                "Select 2+ Papers to Compare",
                options=list(doc_map.keys()),
                default=list(doc_map.keys())[: min(3, len(doc_map))],
            )
            if st.button("Generate Comparison Report", type="primary"):
                sel_docs = [doc_map[lbl] for lbl in sel_labels]
                if len(sel_docs) < 2:
                    st.error("Select at least 2 papers.")
                elif not llm_service.is_configured():
                    st.error("LLM backend is not configured. Open Settings to enable Local LoRA or Cloud Fallback.")
                else:
                    with st.spinner("Comparing papers..."):
                        comp = ComparisonEngine(llm_service).compare(sel_docs)
                    if not comp.success:
                        st.error(comp.error_message)
                    else:
                        rep = report_service.build_comparison_report(proj_name, sel_docs, comp)
                        st.session_state["export_ready_report"] = (
                            "scholarsync_comparison_report",
                            rep,
                            comp.rows,
                        )

        elif report_type == "Research Gap Report":
            sel_labels = st.multiselect(
                "Select Papers to Analyze",
                options=list(doc_map.keys()),
                default=list(doc_map.keys()),
            )
            if st.button("Generate Research Gap Report", type="primary"):
                sel_docs = [doc_map[lbl] for lbl in sel_labels]
                if not sel_docs:
                    st.error("Select at least 1 paper.")
                elif not llm_service.is_configured():
                    st.error("LLM backend is not configured. Open Settings to enable Local LoRA or Cloud Fallback.")
                else:
                    with st.spinner("Analyzing potential research gaps..."):
                        gap = ResearchGapEngine(llm_service).analyze(sel_docs)
                    if not gap.success:
                        st.error(gap.error_message)
                    else:
                        rep = report_service.build_gap_report(proj_name, sel_docs, gap)
                        st.session_state["export_ready_report"] = ("scholarsync_research_gap_report", rep, None)

    ready = st.session_state.get("export_ready_report")
    if ready:
        base_name, rep_obj, csv_rows = ready
        st.divider()
        _render_download_buttons(rep_obj, base_name, csv_rows=csv_rows)
