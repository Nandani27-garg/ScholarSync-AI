"""Module 8: Section-Wise Research Paper Summarizer."""

from __future__ import annotations

from typing import Any

import streamlit as st

from core.pdf_processor import PDFProcessor
from core.summarizer import PaperSummarizer, PaperSummaryResult, _parse_json_object, format_summary_markdown


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    llm_service = ctx["llm_service"]
    active_project_id = ctx["active_project_id"]

    st.header("📝 Paper Summarizer")
    st.caption(
        "Automatically detects academic sections (or falls back to page ranges when headings are absent) "
        "and produces grounded, non-repetitive summaries."
    )

    docs = db.list_documents(project_id=active_project_id, status="indexed")
    if not docs:
        st.warning("No indexed papers available. Upload PDFs in 'My Research Library' first.")
        return

    doc_map = {f"{d['original_filename']} ({d['page_count']}p)": d for d in docs}
    selected_label = st.selectbox("Select Research Paper", options=list(doc_map.keys()))
    doc = doc_map[selected_label]

    summarizer = PaperSummarizer(llm_service=llm_service)
    pages = PDFProcessor.load_extracted_pages(doc.get("extracted_text_path") or "")
    detected_sections, used_fallback = summarizer.detect_sections(pages)

    with st.expander(
        f"Detected Document Structure ({len(detected_sections)} segments"
        + (" — page-range fallback)" if used_fallback else ")"),
        expanded=False,
    ):
        for sec in detected_sections:
            st.markdown(f"**{sec.name}** (pp. {sec.start_page}-{sec.end_page}) — {len(sec.text)} chars")

    if st.button("Generate Grounded Paper Summary", type="primary"):
        if not llm_service.is_configured():
            st.error("LLM backend is not configured. Open Settings to configure Local Model or Cloud Fallback.")
        else:
            with st.spinner("Analyzing sections and generating summary..."):
                result = summarizer.summarize(
                    document_id=doc["id"],
                    document_name=doc["original_filename"],
                    pages=pages,
                )
            st.session_state[f"summary_res_{doc['id']}"] = result

    result = st.session_state.get(f"summary_res_{doc['id']}")
    if result:
        if not result.success:
            st.error(result.error_message)
            return

        if result.used_fallback_segmentation:
            st.info(
                "Standard section headings were limited or absent in this PDF; ScholarSync AI used "
                "sequential page-range segmentation without inventing section boundaries."
            )

        # Defensive guard: if overall_summary holds unparsed JSON from an older cached result, parse it cleanly
        if result.overall_summary and result.overall_summary.lstrip().startswith(("{", "```")):
            recovered = _parse_json_object(result.overall_summary)
            if recovered:
                result = PaperSummaryResult(
                    document_id=result.document_id,
                    document_name=result.document_name,
                    detected_sections=result.detected_sections,
                    used_fallback_segmentation=result.used_fallback_segmentation,
                    paper_type=str(recovered.get("paper_type", result.paper_type)).strip().lower(),
                    overall_summary=str(recovered.get("overall_summary", "")),
                    section_summaries={
                        str(k): str(v)
                        for k, v in (recovered.get("section_summaries") or {}).items()
                        if str(v).strip()
                    },
                    contributions=[str(x) for x in (recovered.get("contributions") or [])],
                    methodology=str(recovered.get("methodology", "Not reported")),
                    datasets=str(recovered.get("datasets", "")),
                    key_findings=[str(x) for x in (recovered.get("key_findings") or [])],
                    limitations=[str(x) for x in (recovered.get("limitations") or [])],
                    success=True,
                )

        st.subheader("Overall Summary")
        st.markdown(result.overall_summary or "Summary not available.")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Methodology")
            st.markdown(result.methodology or "Not reported")
            st.subheader("Key Contributions")
            for item in result.contributions:
                st.markdown(f"- {item}")
            if not result.contributions:
                st.caption("None explicitly extracted.")
        with c2:
            ds_val = (result.datasets or "").strip()
            if ds_val:
                st.subheader("Datasets")
                st.markdown(ds_val)
            st.subheader("Key Findings")
            for item in result.key_findings:
                st.markdown(f"- {item}")
            if not result.key_findings:
                st.caption("None explicitly extracted.")
            st.subheader("Limitations")
            for item in result.limitations:
                st.markdown(f"- {item}")
            if not result.limitations:
                st.caption("No explicit limitations reported.")

        if result.section_summaries:
            st.subheader("Section-by-Section Summary")
            for sec_name, sec_summary in result.section_summaries.items():
                with st.expander(sec_name, expanded=True):
                    st.markdown(sec_summary)

        st.divider()
        if st.button("🔖 Save Summary to Saved Research", key=f"save_summary_{doc['id']}"):
            summary_md = format_summary_markdown(result)
            db.add_bookmark(
                question=f"Paper Summary: {result.document_name}",
                answer=summary_md,
                citations=[
                    {
                        "document_id": doc["id"],
                        "document_name": result.document_name,
                        "page_number": 1,
                        "chunk_id": f"summary_doc_{doc['id']}",
                        "passage": result.overall_summary,
                        "similarity": 1.0,
                        "verified_on_page": True,
                        "verification_note": "Generated from extracted document pages.",
                    }
                ],
                note="Saved Paper Summary",
                project_id=doc.get("project_id") or active_project_id,
            )
            st.success("Summary saved to Saved Research!")
            st.toast("Saved summary to Saved Research!")
