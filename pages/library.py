"""Module 2 & 3: Multi-PDF Upload, Document Management, and Text/OCR Inspection."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.cards import status_badge_html
from core.pdf_processor import PDFProcessor


def render(ctx: dict[str, Any]) -> None:
    db = ctx["db"]
    doc_service = ctx["doc_service"]
    active_project_id = ctx["active_project_id"]

    st.header("My Research Library")
    st.caption("Upload multiple research PDFs, organize them into projects, and inspect extracted page text & OCR output.")

    # 1. Project creation & management
    with st.expander("Manage Research Projects", expanded=False):
        pcol1, pcol2 = st.columns([1.2, 1.8])
        with pcol1:
            with st.form("create_project_form", clear_on_submit=True):
                new_proj_name = st.text_input("New Project Name", placeholder="e.g., Medical RAG Survey")
                new_proj_desc = st.text_input("Description (optional)", placeholder="Scope and research goal")
                if st.form_submit_button("Create Project", type="primary"):
                    if not new_proj_name.strip():
                        st.error("Project name is required.")
                    else:
                        try:
                            db.create_project(new_proj_name, new_proj_desc)
                            st.success(f"Created project '{new_proj_name.strip()}'.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not create project: {exc}")
        with pcol2:
            projects = db.list_projects()
            for proj in projects:
                st.markdown(
                    f"- **{proj['name']}** ({proj.get('document_count', 0)} paper(s)) — {proj.get('description') or 'No description'}"
                )

    st.divider()

    # 2. Multi-PDF Upload
    st.subheader("Upload Research PDFs")
    projects = db.list_projects()
    proj_map = {p["name"]: p["id"] for p in projects}
    default_proj_idx = 0
    if active_project_id is not None:
        for idx, p in enumerate(projects):
            if p["id"] == active_project_id:
                default_proj_idx = idx
                break

    ucol1, ucol2 = st.columns([1.5, 1])
    with ucol1:
        target_proj_name = st.selectbox(
            "Assign Uploaded Papers to Project",
            options=list(proj_map.keys()),
            index=default_proj_idx,
            key="upload_target_project",
        )
    with ucol2:
        force_ocr = st.checkbox(
            "Force OCR on all pages",
            value=False,
            help="Use Tesseract OCR even if embedded PDF text exists.",
        )

    uploaded_files = st.file_uploader(
        "Select one or more research PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="multi_pdf_uploader",
    )

    if uploaded_files and st.button("Process & Index Uploaded PDFs", type="primary"):
        target_project_id = proj_map[target_proj_name]
        overall_bar = st.progress(0.0, text="Starting upload...")
        total = len(uploaded_files)
        results = []

        for idx, uf in enumerate(uploaded_files):
            file_bytes = uf.getvalue()

            def _cb(msg: str, frac: float, i: int = idx) -> None:
                pct = min(1.0, (i + frac) / total)
                overall_bar.progress(pct, text=f"[{i + 1}/{total}] {msg}")

            res = doc_service.ingest_pdf_bytes(
                filename=uf.name,
                file_bytes=file_bytes,
                project_id=target_project_id,
                force_ocr=force_ocr,
                progress_cb=_cb,
            )
            results.append(res)

        overall_bar.progress(1.0, text="All files processed.")
        for res in results:
            if res["status"] == "indexed":
                st.success(f"**{res['filename']}**: {res['message']}")
                if res.get("warnings"):
                    st.warning("Warnings: " + "; ".join(res["warnings"][:3]))
            elif res["status"] == "duplicate":
                st.warning(f"**{res['filename']}**: {res['message']}")
            else:
                st.error(f"**{res['filename']}**: {res['message']}")

    st.divider()

    # 3. Document Inventory
    inv_col1, inv_col2 = st.columns([2, 1])
    with inv_col1:
        st.subheader("Uploaded Documents")
    with inv_col2:
        if st.button("Re-index & Refresh All Metadata", use_container_width=True, key="lib_reindex_all"):
            all_docs = db.list_documents(project_id=active_project_id)
            if not all_docs:
                st.info("No documents available to re-index.")
            else:
                bar = st.progress(0.0, text="Refreshing metadata & re-indexing...")
                results = doc_service.reprocess_all_documents(
                    project_id=active_project_id,
                    progress_cb=lambda msg, pct: bar.progress(pct, text=msg),
                )
                ok_cnt = sum(1 for r in results if r.get("status") == "indexed")
                err_cnt = len(results) - ok_cnt
                st.success(f"Refreshed {ok_cnt} document(s)" + (f" ({err_cnt} failed)" if err_cnt else "") + ".")
                st.rerun()

    fcol1, fcol2 = st.columns([2, 1])
    with fcol1:
        search_txt = st.text_input("Filter documents by filename, title, or author", key="lib_search")
    with fcol2:
        status_filter = st.selectbox("Status", options=["All", "indexed", "failed", "processing"])

    docs = db.list_documents(
        project_id=active_project_id,
        status=None if status_filter == "All" else status_filter,
        search_query=search_txt,
    )

    if not docs:
        st.info("No documents match the current filter.")
        return

    for doc in docs:
        doc_id = doc["id"]
        size_kb = round(doc["file_size_bytes"] / 1024, 1)
        header = (
            f"{doc['original_filename']}  |  Status: {doc['status'].upper()}  |  "
            f"{doc['page_count']} pages  |  {doc['chunk_count']} chunks  |  {size_kb} KB"
        )
        with st.expander(header, expanded=False):
            m1, m2 = st.columns([2, 1])
            with m1:
                st.markdown(
                    f"Status: {status_badge_html(doc['status'].upper())}",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Title:** {doc.get('title') or 'Not reported in PDF metadata'}")
                st.markdown(f"**Authors:** {doc.get('authors') or 'Not reported in PDF metadata'}")
                st.markdown(f"**Publication Year:** {doc.get('publication_year') or 'Not reported'}")
                st.markdown(
                    f"**Project:** {doc.get('project_name') or 'Unassigned'} &bull; "
                    f"**OCR Pages:** {doc.get('ocr_pages_count', 0)} &bull; "
                    f"**SHA-256:** `{doc['file_hash'][:16]}...`"
                )
                if doc.get("abstract"):
                    st.caption(f"Extracted Abstract: {doc['abstract'][:450]}...")
                if doc.get("error_message"):
                    st.warning(f"Notes/Errors: {doc['error_message']}")

            with m2:
                # Reassign project
                proj_names = list(proj_map.keys())
                cur_proj = doc.get("project_name")
                cur_idx = proj_names.index(cur_proj) if cur_proj in proj_names else 0
                new_proj = st.selectbox(
                    "Project",
                    options=proj_names,
                    index=cur_idx,
                    key=f"move_proj_{doc_id}",
                )
                if new_proj != cur_proj:
                    if st.button("Update Project", key=f"btn_move_{doc_id}"):
                        doc_service.move_document_to_project(doc_id, proj_map[new_proj])
                        st.success("Project updated.")
                        st.rerun()

                b1, b2 = st.columns(2)
                with b1:
                    if st.button("Reprocess", key=f"reproc_{doc_id}", use_container_width=True):
                        with st.spinner("Reprocessing PDF..."):
                            r = doc_service.reprocess_document(doc_id)
                        if r["status"] == "indexed":
                            st.success(r["message"])
                        else:
                            st.error(r["message"])
                        st.rerun()
                with b2:
                    if st.button("Delete", key=f"del_{doc_id}", type="secondary", use_container_width=True):
                        doc_service.delete_document(doc_id)
                        st.success(f"Deleted '{doc['original_filename']}'.")
                        st.rerun()

            # Extracted text verification / debugging viewer
            extracted_path = doc.get("extracted_text_path") or ""
            if extracted_path or doc.get("pages_json"):
                if st.checkbox("Inspect Extracted Page Text (Debug / Verification)", key=f"inspect_{doc_id}"):
                    pages = PDFProcessor.load_pages_for_document(doc)
                    if not pages:
                        st.warning("No extracted page data found.")
                    else:
                        page_nums = [p.page_number for p in pages]
                        sel_page = st.selectbox(
                            "Select Page",
                            options=page_nums,
                            key=f"page_sel_{doc_id}",
                        )
                        p_obj = next((p for p in pages if p.page_number == sel_page), None)
                        if p_obj:
                            st.caption(
                                f"Page {p_obj.page_number} | Characters: {p_obj.char_count} | "
                                f"OCR Used: {'Yes' if p_obj.used_ocr else 'No'}"
                            )
                            st.text_area(
                                "Extracted Page Text",
                                value=p_obj.text,
                                height=260,
                                key=f"page_txt_{doc_id}_{sel_page}",
                            )
