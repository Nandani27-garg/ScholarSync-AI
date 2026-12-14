"""Tests for page-wise citation verification and evidence-based answer verification."""

from __future__ import annotations

from pathlib import Path

from core.answer_verifier import AnswerVerifier
from core.citation_manager import CitationManager
from core.pdf_processor import PDFProcessor
from database.db_manager import DatabaseManager
from database.models import PageText, RetrievedChunk


def test_citation_verification_against_extracted_pages(tmp_path: Path):
    db = DatabaseManager(tmp_path / "cite.db")
    doc_id = db.create_document(
        project_id=1,
        original_filename="rag_healthcare.pdf",
        stored_filename="rag_healthcare.pdf",
        file_path=str(tmp_path / "rag_healthcare.pdf"),
        file_hash="abc123",
        file_size_bytes=100,
    )
    extracted_json = tmp_path / "doc_pages.json"
    from core.pdf_processor import ExtractedDocument

    PDFProcessor.save_extracted_pages(
        ExtractedDocument(
            file_path="rag_healthcare.pdf",
            page_count=2,
            pages=[
                PageText(page_number=1, text="Introduction to clinical retrieval systems."),
                PageText(page_number=2, text="MediRAG achieved 86.4% accuracy on the PubMedQA benchmark."),
            ],
        ),
        extracted_json,
    )
    db.update_document_processing(
        document_id=doc_id,
        status="indexed",
        page_count=2,
        chunk_count=2,
        extracted_text_path=str(extracted_json),
    )

    chunks = [
        RetrievedChunk(
            chunk_id="doc1_p2_c1",
            document_id=doc_id,
            document_name="rag_healthcare.pdf",
            project_id=1,
            page_number=2,
            chunk_index=1,
            text="MediRAG achieved 86.4% accuracy on the PubMedQA benchmark.",
            similarity=0.91,
        )
    ]

    cm = CitationManager(db=db)
    citations = cm.build_citations(chunks)
    assert len(citations) == 1
    assert citations[0].verified_on_page is True

    # Audit a valid citation vs a fabricated citation
    audit = cm.audit_answer_citations(
        "MediRAG reached 86.4% accuracy [rag_healthcare.pdf, p. 2], while another claim cites [fake_paper.pdf, p. 9].",
        chunks,
    )
    assert len(audit["valid_citations"]) == 1
    assert len(audit["unverified_citations"]) == 1
    assert audit["unverified_citations"][0]["document_name"] == "fake_paper.pdf"


def test_answer_verifier_detects_supported_unsupported_and_conflicts():
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id=1,
            document_name="paper_a.pdf",
            project_id=1,
            page_number=2,
            chunk_index=0,
            text="MediRAG achieved 86.4% accuracy on PubMedQA using dense retrieval.",
            similarity=0.88,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id=2,
            document_name="paper_b.pdf",
            project_id=1,
            page_number=4,
            chunk_index=0,
            text="HybridBM25 achieved 79.2% accuracy on PubMedQA using sparse and dense retrieval.",
            similarity=0.84,
        ),
    ]
    verifier = AnswerVerifier()

    # Supported + conflicting metric across papers
    rep_conflict = verifier.verify(
        "MediRAG achieved 86.4% accuracy on PubMedQA [paper_a.pdf, p. 2].",
        chunks,
    )
    assert rep_conflict.overall_status == "Conflicting Evidence"
    assert len(rep_conflict.conflicting_evidence) >= 1

    # Single paper supported claim
    rep_ok = verifier.verify(
        "MediRAG achieved 86.4% accuracy on PubMedQA using dense retrieval [paper_a.pdf, p. 2].",
        [chunks[0]],
    )
    assert rep_ok.overall_status == "Supported"

    # Fabricated statistic flagged as unsupported
    rep_bad = verifier.verify(
        "MediRAG achieved 99.9% accuracy on ImageNet [paper_a.pdf, p. 2].",
        [chunks[0]],
    )
    assert rep_bad.overall_status in {"Partially Supported", "Insufficient Evidence"}
    assert len(rep_bad.unsupported_claims) >= 1


def test_answer_verifier_skips_headings_boilerplate_filenames_and_unrelated_subtopics():
    rag_chunk = RetrievedChunk(
        chunk_id="c_rag",
        document_id=10,
        document_name="11.pdf",
        project_id=1,
        page_number=2,
        chunk_index=0,
        text=(
            "Retrieval-Augmented Generation combines dense passage embeddings with generator decoding "
            "to ground answers and requires no manual rule templates."
        ),
        similarity=0.89,
    )
    ir_chunk = RetrievedChunk(
        chunk_id="c_ir",
        document_id=11,
        document_name="14.pdf",
        project_id=1,
        page_number=5,
        chunk_index=0,
        text=(
            "Information retrieval evaluation measures precision and recall on ranked lists, "
            "achieving 0.81 recall@5 across standard test collections."
        ),
        similarity=0.85,
    )

    answer = (
        "Based on the retrieved research context, here is an overview of both methods.\n\n"
        "### 1. RAG Architecture\n"
        "- In 11.pdf, Retrieval-Augmented Generation combines dense passage embeddings with generator decoding "
        "to ground answers [11.pdf, p. 2].\n\n"
        "### 2. IR Evaluation Metrics\n"
        "- According to 14.pdf, information retrieval evaluation measures precision and recall on ranked lists, "
        "achieving 0.81 recall@5 [14.pdf, p. 5].\n\n"
        "In summary, these papers address complementary stages of retrieval and generation."
    )

    verifier = AnswerVerifier()
    rep = verifier.verify(answer, [rag_chunk, ir_chunk])

    # Must NOT false-positive on "Conflicting Evidence", headings, boilerplate, or "11.pdf"/"14.pdf"
    assert rep.overall_status == "Supported"
    assert rep.conflicting_evidence == []
    assert rep.unsupported_claims == []
    assert len(rep.supported_claims) == 2


def test_clean_verification_claim_text_and_insufficient_evidence_ui_hiding(tmp_path: Path):
    from components.citations import clean_verification_claim_text
    from database.db_manager import DatabaseManager
    from streamlit.testing.v1 import AppTest

    # 1. Clean math text avoids KaTeX dual-DOM screen-reader duplication
    cleaned = clean_verification_claim_text(
        r"ColBERT computes $\text{MaxSim}(Q, D)$ and evaluates $\text{Precision}@k$ with $\alpha = 0.5$."
    )
    assert "MaxSim(Q, D)" in cleaned
    assert "Precision@k" in cleaned
    assert "α = 0.5" in cleaned
    assert "$" not in cleaned

    # 2. On Insufficient Evidence, Source Citations & Bookmark button are hidden in AI Research Chat
    db_path = tmp_path / "chat_ui.db"
    db = DatabaseManager(db_path)
    doc_id = db.create_document(
        project_id=1,
        original_filename="indexed_paper.pdf",
        stored_filename="indexed_paper.pdf",
        file_path=str(tmp_path / "indexed_paper.pdf"),
        file_hash="hash_ui_1",
        file_size_bytes=123,
        status="indexed",
    )
    db.update_document_processing(doc_id, status="indexed", page_count=1, chunk_count=1)
    sess_id = db.create_chat_session("Out of Scope Test", project_id=1, selected_doc_ids=[doc_id])
    db.add_chat_message(sess_id, "user", "What is the weather in Tokyo?")
    db.add_chat_message(
        sess_id,
        "assistant",
        "The answer cannot be established from the uploaded documents.",
        citations=[
            {
                "document_id": doc_id,
                "document_name": "indexed_paper.pdf",
                "page_number": 1,
                "chunk_id": "c1",
                "passage": "Unrelated passage.",
                "similarity": 0.15,
                "verified_on_page": False,
                "verification_note": "Test",
            }
        ],
        verification={"overall_status": "Insufficient Evidence", "summary": "Out of scope."},
    )

    from pages import research_chat

    def _run_chat_page(db_p: str, s_id: int):
        import streamlit as st
        from database.db_manager import DatabaseManager
        from pages.research_chat import render

        class _DummyLLM:
            def is_configured(self):
                return True

        st.session_state["active_chat_session_id"] = s_id
        render(
            {
                "db": DatabaseManager(db_p),
                "chat_service": None,
                "retriever": None,
                "llm_service": _DummyLLM(),
                "active_project_id": 1,
            }
        )

    at = AppTest.from_function(_run_chat_page, args=(str(db_path), sess_id)).run()
    assert not at.exception
    expander_labels = [e.label for e in at.expander]
    button_labels = [b.label for b in at.button]
    assert not any("Source Citations & Retrieved Passages" in lbl for lbl in expander_labels)
    assert "🔖 Bookmark Answer" not in button_labels
