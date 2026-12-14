"""Tests for universal PDF math glyph deduplication, LaTeX prompt instructions, and PDF/DOCX equation rendering."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pymupdf as fitz
from docx import Document as DocxDocument

from config import LATEX_MATH_INSTRUCTION, STRICT_RAG_SYSTEM_PROMPT
from core.comparison_engine import ComparisonEngine
from core.pdf_processor import ExtractedDocument, PDFProcessor
from core.research_gap_engine import ResearchGapEngine
from core.summarizer import PaperSummarizer
from core.text_chunker import TextChunker
from database.models import PageText
from services.export_service import ExportService, latex_to_segments
from services.llm_service import LLMService
from services.report_service import ReportService, StructuredReport
from tests.conftest import MockLLMProvider


def test_pdf_and_chunk_math_glyph_deduplication():
    # Dual-layer PDF overlay: Mathematical Alphanumeric Symbols + spaced ASCII/Greek echoes
    raw = "Term weight 𝑡𝑓 t f and 𝛼 α with 𝑖𝑑𝑓 i d f and 𝑥_i _i"
    cleaned = PDFProcessor.normalize_unicode_and_math(raw)
    assert "tf" in cleaned
    assert "tf t f" not in cleaned
    assert "α α" not in cleaned
    assert "idf i d f" not in cleaned
    assert "x_i" in cleaned
    assert "_i _i" not in cleaned

    # Orphaned subscript/superscript line breaks rejoin cleanly
    broken_lines = "Weight x\n_i and energy:\nE\n=\nm\nc\n^2"
    post = PDFProcessor.postprocess_extracted_text(broken_lines)
    assert "x_i" in post
    assert "E = m c^2" in post

    # TextChunker applies normalization before producing ChromaDB chunks
    chunks = TextChunker(chunk_size=500, chunk_overlap=50).chunk_pages(
        [PageText(page_number=1, text="Score 𝑡𝑓 t f + ∑∑ αα")],
        document_id=1,
        document_name="math.pdf",
    )
    assert len(chunks) == 1
    assert chunks[0].text == "Score tf + ∑ α"


def test_all_llm_modules_include_latex_math_instruction(tmp_path: Path):
    assert "$...$" in STRICT_RAG_SYSTEM_PROMPT
    assert "$$...$$" in STRICT_RAG_SYSTEM_PROMPT

    pages_json = tmp_path / "doc.json"
    PDFProcessor.save_extracted_pages(
        ExtractedDocument(
            file_path="doc.pdf",
            page_count=1,
            pages=[PageText(1, "Abstract\nWe compute loss.\n1. Introduction\nDetails.\n2. Conclusion\nEnd.")],
        ),
        pages_json,
    )
    doc_rec = {"id": 1, "original_filename": "doc.pdf", "extracted_text_path": str(pages_json), "page_count": 1}
    doc_rec2 = {"id": 2, "original_filename": "doc2.pdf", "extracted_text_path": str(pages_json), "page_count": 1}

    # Summarizer
    sum_mock = MockLLMProvider(json.dumps({"overall_summary": "ok"}))
    PaperSummarizer(LLMService(provider=sum_mock)).summarize(1, "doc.pdf", extracted_text_path=str(pages_json))
    assert LATEX_MATH_INSTRUCTION in sum_mock.calls[0]["system_prompt"]

    # Comparison
    comp_mock = MockLLMProvider(json.dumps({"papers": {}}))
    ComparisonEngine(LLMService(provider=comp_mock)).compare([doc_rec, doc_rec2])
    assert LATEX_MATH_INSTRUCTION in comp_mock.calls[0]["system_prompt"]

    # Research Gap
    gap_mock = MockLLMProvider(json.dumps({"potential_gaps": []}))
    ResearchGapEngine(LLMService(provider=gap_mock)).analyze([doc_rec])
    assert LATEX_MATH_INSTRUCTION in gap_mock.calls[0]["system_prompt"]

    # Literature Review Draft
    lit_mock = MockLLMProvider("### Overview\nTest.")
    ReportService(LLMService(provider=lit_mock)).generate_literature_review_draft("Proj", [doc_rec])
    assert LATEX_MATH_INSTRUCTION in lit_mock.calls[0]["system_prompt"]


def test_latex_segments_and_pdf_docx_equation_exports():
    segs = latex_to_segments(r"\frac{a + b}{c} + x_i^2")
    assert any(k == "sub" and v == "i" for k, v in segs)
    assert any(k == "sup" and v == "2" for k, v in segs)
    assert any(k == "math_text" and "(a + b)/c" in v for k, v in segs)

    report = StructuredReport(
        title="Equation Export Test",
        report_type="Literature Review Draft",
        project_name="Math & Physics",
        document_names=["paper.pdf"],
        sections=[
            (
                "Formulas",
                (
                    "### Weighted Loss\n"
                    "We define $\\alpha + \\beta \\leq \\gamma$ with term $x_i^2$ and $\\frac{tf}{idf}$ [paper.pdf, p. 2].\n\n"
                    "$$\\sum_{i=1}^{n} w_i \\cdot x_i \\approx \\log(Z)$$\n\n"
                    "Funding cost was $100 and $200 million (or \\$50 per unit)."
                ),
            )
        ],
        references=['[1] A. Researcher (2024). "Equations". Source file: paper.pdf (5 pages).'],
    )

    # 1. PDF Export check via PyMuPDF text extraction
    pdf_bytes = ExportService.to_pdf_bytes(report)
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
        pdf_text = "\n".join(p.get_text("text") for p in pdf_doc)
    assert "α + β ≤ γ" in pdf_text
    assert "∑" in pdf_text
    assert "≈" in pdf_text
    assert "log(Z)" in pdf_text
    assert "tf/idf" in pdf_text
    assert "$100 and $200 million" in pdf_text
    assert "$50 per unit" in pdf_text
    assert "\\alpha" not in pdf_text
    assert "\\sum" not in pdf_text
    assert "\\frac" not in pdf_text
    assert "$$" not in pdf_text

    # 2. DOCX Export check via python-docx
    docx_bytes = ExportService.to_docx_bytes(report)
    word_doc = DocxDocument(io.BytesIO(docx_bytes))
    full_text = "\n".join(p.text for p in word_doc.paragraphs)
    assert "α + β ≤ γ" in full_text
    assert "∑" in full_text
    assert "≈" in full_text
    assert "tf/idf" in full_text
    assert "$100 and $200 million" in full_text
    assert "\\alpha" not in full_text
    assert "\\sum" not in full_text
    assert "$$" not in full_text

    # Native Word superscript / subscript runs verified
    all_runs = [run for p in word_doc.paragraphs for run in p.runs]
    assert any(r.font.superscript and r.text == "2" for r in all_runs)
    assert any(r.font.subscript and r.text == "i" for r in all_runs)


def test_cases_environment_and_plain_text_math_in_pdf_docx_exports():
    cases_md = (
        "### Term Frequency and IDF\n"
        "- Inline IDF: $\\text{idf}(t) = \\log_{10}\\left(\\frac{N}{\\text{df}(t)}\\right)$ [paper.pdf, p. 3]\n\n"
        "$$\n"
        "\\text{tf}(t, d) = \\begin{cases}\n"
        "1 + \\log_{10}(\\text{count}(t, d)) & \\text{if } \\text{count}(t, d) > 0 \\\\\n"
        "0 & \\text{otherwise}\n"
        "\\end{cases}\n"
        "$$"
    )
    report = StructuredReport(
        title="TF-IDF Math Export Test",
        report_type="Paper Summary",
        project_name="IR",
        document_names=["paper.pdf"],
        sections=[("Scoring Formulas", cases_md)],
    )

    # Check PDF export
    pdf_bytes = ExportService.to_pdf_bytes(report)
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
        pdf_text = "\n".join(p.get_text("text") for p in pdf_doc)
    assert "idf(t) = log10(N / df(t))" in pdf_text
    assert "tf(t, d) = 1 + log10(count(t, d)) if count(t, d) > 0 else 0" in pdf_text
    for forbidden in ("$", "$$", "\\text", "\\begin", "\\end", "\\\\", "&", "{", "}", "_"):
        assert forbidden not in pdf_text

    # Check DOCX export
    docx_bytes = ExportService.to_docx_bytes(report)
    word_doc = DocxDocument(io.BytesIO(docx_bytes))
    docx_text = "\n".join(p.text for p in word_doc.paragraphs)
    assert "idf(t) = log10(N / df(t))" in docx_text
    assert "tf(t, d) = 1 + log10(count(t, d)) if count(t, d) > 0 else 0" in docx_text
    for forbidden in ("$", "$$", "\\text", "\\begin", "\\end", "\\\\", "&", "{", "}", "_"):
        assert forbidden not in docx_text
