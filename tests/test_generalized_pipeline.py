"""Tests for universal metadata extraction, Unicode/math normalization, H3 report hierarchy, and clean PDF/DOCX exports."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pymupdf as fitz
from docx import Document as DocxDocument

from core.pdf_processor import PDFProcessor
from database.db_manager import DatabaseManager
from services.document_service import DocumentService
from services.export_service import ExportService
from services.llm_service import LLMService
from services.report_service import ReportService, StructuredReport, enforce_h3_hierarchy
from tests.conftest import DeterministicTestEmbedder, MockLLMProvider, create_sample_pdf


def test_universal_metadata_extraction_across_pages_and_clean_references(tmp_path: Path):
    from config import AppConfig

    pdf_path = create_sample_pdf(
        tmp_path / "ieee_report.pdf",
        pages_text=[
            (
                "IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, DRAFT 2026-01-10\n"
                "Scalable Graph Retrieval for Scientific Corpora\n"
                "Dr. Maya Lin, Prof. Carlos Mendez\n"
                "Stanford University | maya@stanford.edu\n"
                "Abstract\n"
                "For instance, a user named John Example might query graphs. Published 2024."
            ),
            (
                "1. Introduction\n"
                "This technical report evaluates graph retrieval across multiple domains."
            ),
        ],
        title="Untitled",
        author="Microsoft Word",
    )

    captured_prompts: list[str] = []

    def _responder(prompt: str, sys: str) -> str:
        captured_prompts.append(prompt)
        return json.dumps(
            {
                "title": "Scalable Graph Retrieval for Scientific Corpora",
                "authors": ["Maya Lin", "Carlos Mendez", "Stanford University"],
                "year": "2024",
            }
        )

    cfg = AppConfig(
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        chroma_dir=tmp_path / "data" / "chroma",
        exports_dir=tmp_path / "data" / "exports",
        evaluations_dir=tmp_path / "data" / "evaluations",
        db_path=tmp_path / "data" / "meta.db",
    )
    db = DatabaseManager(cfg.db_path)
    llm = LLMService(provider=MockLLMProvider(_responder))
    svc = DocumentService(
        db=db,
        config=cfg,
        embedding_manager=DeterministicTestEmbedder(),
        llm_service=llm,
    )

    res = svc.ingest_pdf_bytes("ieee_report.pdf", pdf_path.read_bytes(), project_id=1)
    assert res["status"] == "indexed"
    assert len(captured_prompts) == 1
    assert "[Page 1]" in captured_prompts[0] and "[Page 2]" in captured_prompts[0]

    stored = db.get_document(res["document_id"])
    assert stored["title"] == "Scalable Graph Retrieval for Scientific Corpora"
    # Affiliation ("Stanford University") is stripped even if returned by model
    assert stored["authors"] == "Maya Lin, Carlos Mendez"
    assert stored["publication_year"] == "2024"

    rep = ReportService().build_cited_qa_report("Graph Project", [stored], [])
    assert len(rep.references) == 1
    assert 'Maya Lin, Carlos Mendez (2024). "Scalable Graph Retrieval for Scientific Corpora".' in rep.references[0]


def test_universal_math_and_unicode_normalization():
    # Ligatures, NFKC styled math glyphs, faux-bold duplicated Greek/math symbols, and repeated subscripts
    noisy = "Efﬁcient ﬂow: 𝑓(𝑥_i _i) ≈≈ ∑∑ αα + ββ ×× 10\u00a0units"
    cleaned = PDFProcessor.normalize_unicode_and_math(noisy)
    assert "Efficient flow:" in cleaned
    assert "f(x_i)" in cleaned
    assert "≈ ∑ α + β × 10 units" in cleaned


def test_strict_h3_hierarchy_and_clean_pdf_docx_export_without_raw_markdown(tmp_path: Path):
    # 1. Verify enforce_h3_hierarchy normalizes H1/H2 into H3
    raw_body = "# Top Heading\n## Sub Heading\n### Already H3\n#### Deeper H4"
    normalized = enforce_h3_hierarchy(raw_body)
    assert normalized.splitlines() == [
        "### Top Heading",
        "### Sub Heading",
        "### Already H3",
        "#### Deeper H4",
    ]

    # 2. Verify Literature Review prompt mandates ### headings
    captured: list[str] = []

    def _lit_responder(prompt: str, sys: str) -> str:
        captured.append(prompt)
        return (
            "## Thematic Overview\n"
            "Papers emphasize **grounded** *retrieval* [paper_a.pdf, p. 2].\n\n"
            "### Methodological Trends\n"
            "- Dense retrieval with `all-MiniLM-L6-v2` [paper_a.pdf, p. 2]\n"
            "- Hybrid **BM25** fusion [paper_b.pdf, p. 4]\n\n"
            "| Method | Score |\n| --- | --- |\n| Hybrid | 0.89 |"
        )

    lit_report = StructuredReport(
        title="Literature Review Draft — Test",
        report_type="Literature Review Draft (Human Review Required)",
        project_name="Test Project",
        document_names=["paper_a.pdf", "paper_b.pdf"],
        sections=[("Literature Review Draft", enforce_h3_hierarchy(_lit_responder("", "")))],
        references=['[1] Maya Lin (2024). "Graph Retrieval". Source file: paper_a.pdf (4 pages).'],
        disclaimer="Draft requiring human review.",
    )
    body_lines = lit_report.sections[0][1].splitlines()
    assert "## Thematic Overview" not in body_lines
    assert "### Thematic Overview" in body_lines

    # Also test ReportService.generate_literature_review_draft prompt & normalization
    fake_pages_json = tmp_path / "p.json"
    from core.pdf_processor import ExtractedDocument
    from database.models import PageText

    PDFProcessor.save_extracted_pages(
        ExtractedDocument(file_path="p.pdf", page_count=1, pages=[PageText(1, "Grounded retrieval content.")]),
        fake_pages_json,
    )
    lit_svc = ReportService(LLMService(provider=MockLLMProvider(_lit_responder)))
    gen_rep, gen_err = lit_svc.generate_literature_review_draft(
        "Test Project",
        [{"original_filename": "paper_a.pdf", "extracted_text_path": str(fake_pages_json), "page_count": 1}],
    )
    assert gen_err == ""
    assert gen_rep is not None
    assert "### " in captured[-1]
    assert "### Thematic Overview" in gen_rep.sections[0][1].splitlines()

    # 3. Export to PDF and inspect extracted PDF text: zero raw Markdown tokens (###, **, *)
    pdf_bytes = ExportService.to_pdf_bytes(lit_report)
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
        pdf_text = "\n".join(p.get_text("text") for p in pdf_doc)
    assert "Thematic Overview" in pdf_text
    assert "Methodological Trends" in pdf_text
    assert "[paper_a.pdf, p. 2]" in pdf_text
    assert "###" not in pdf_text
    assert "**" not in pdf_text

    # 4. Export to DOCX and inspect paragraphs, headings, lists, and tables: zero raw Markdown tokens
    docx_bytes = ExportService.to_docx_bytes(lit_report)
    word_doc = DocxDocument(io.BytesIO(docx_bytes))
    all_para_texts = [p.text for p in word_doc.paragraphs]
    full_docx_text = "\n".join(all_para_texts)
    assert "Thematic Overview" in full_docx_text
    assert "Methodological Trends" in full_docx_text
    assert "[paper_a.pdf, p. 2]" in full_docx_text
    assert "###" not in full_docx_text
    assert "**" not in full_docx_text
    assert "*retrieval*" not in full_docx_text
    # Bullet list items rendered as native List Bullet paragraphs without leading '- '
    bullet_paras = [p for p in word_doc.paragraphs if p.style.name == "List Bullet"]
    assert len(bullet_paras) == 2
    assert not bullet_paras[0].text.startswith("- ")
    # Native Word table created from Markdown pipe table
    assert len(word_doc.tables) == 1
    assert word_doc.tables[0].rows[1].cells[0].text == "Hybrid"


def test_excludes_draft_headers_book_titles_example_names_and_refreshes_all_metadata(tmp_path: Path):
    from config import AppConfig

    # 1. Heuristic extraction must reject Draft of August / Language Processing / Mr. Babbage
    pdf_path = tmp_path / "textbook_chapter.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 45), "Draft of August 20, 2024", fontsize=9)
    page.insert_text((50, 62), "Speech and Language Processing", fontsize=10)
    page.insert_text((50, 100), "Sparse Retrieval and Term Weighting", fontsize=18)
    page.insert_text((50, 130), "Daniel Jurafsky, James Martin", fontsize=11)
    page.insert_text(
        (50, 165),
        "1. Introduction\nFor example, Mr. Babbage computed tables with k k and t , d weights.",
        fontsize=10,
    )
    doc.set_metadata({"title": "Microsoft Word - ch14.docx", "author": "Draft of August 20, 2024"})
    doc.save(str(pdf_path))
    doc.close()

    extracted_offline = PDFProcessor().extract(pdf_path)
    assert "Sparse Retrieval and Term Weighting" in extracted_offline.title
    assert "Draft of August" not in extracted_offline.authors
    assert "Language Processing" not in extracted_offline.authors
    assert "Mr. Babbage" not in extracted_offline.authors
    assert "Daniel Jurafsky" in extracted_offline.authors
    assert "James Martin" in extracted_offline.authors
    assert "k and t, d weights" in extracted_offline.pages[0].text

    # Direct Unicode U+1D400-U+1D7FF overlay deduplication check
    math_cleaned = PDFProcessor.normalize_unicode_and_math("Weight 𝑡𝑓 t f with 𝑘 k and 𝑡 , 𝑑")
    assert math_cleaned == "Weight tf with k and t, d"

    # 2. Re-index & Refresh All Metadata updates stale DB + ChromaDB records
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        chroma_dir=tmp_path / "data" / "chroma",
        exports_dir=tmp_path / "data" / "exports",
        evaluations_dir=tmp_path / "data" / "evaluations",
        db_path=tmp_path / "data" / "refresh.db",
    )
    db = DatabaseManager(cfg.db_path)
    svc = DocumentService(db=db, config=cfg, embedding_manager=DeterministicTestEmbedder())
    ingest_res = svc.ingest_pdf_bytes("textbook_chapter.pdf", pdf_path.read_bytes(), project_id=1)
    doc_id = ingest_res["document_id"]

    # Simulate stale cached metadata in SQLite before refresh
    db.update_document_processing(
        document_id=doc_id,
        status="indexed",
        page_count=1,
        chunk_count=1,
        title="Microsoft Word - old.docx",
        authors="Draft of August",
        publication_year="",
    )

    progress_events: list[tuple[str, float]] = []
    refresh_results = svc.reprocess_all_documents(
        progress_cb=lambda msg, pct: progress_events.append((msg, pct))
    )
    assert len(refresh_results) == 1
    assert refresh_results[0]["status"] == "indexed"
    assert progress_events[-1][1] == 1.0

    refreshed = db.get_document(doc_id)
    assert "Sparse Retrieval and Term Weighting" in refreshed["title"]
    assert "Daniel Jurafsky" in refreshed["authors"]
    assert "Draft of August" not in refreshed["authors"]

