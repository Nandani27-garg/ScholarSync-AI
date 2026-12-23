"""Tests for chunk deduplication, cross-encoder reranking, Hybrid BM25+Vector retrieval, smart metadata, and table/math formatting."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf as fitz

from core.pdf_processor import PDFProcessor
from core.retrieval import SemanticRetriever, deduplicate_chunks
from core.text_chunker import TextChunker
from core.vector_store import VectorStore
from database.models import PageText, RetrievedChunk
from services.export_service import ExportService
from services.llm_service import LLMService
from services.report_service import StructuredReport
from tests.conftest import DeterministicTestEmbedder, MockLLMProvider


def test_deduplicate_chunks_removes_near_duplicates():
    c1 = RetrievedChunk("c1", 1, "a.pdf", 1, 1, 0, "Hybrid retrieval fuses BM25 and dense cosine embeddings via RRF.", 0.91)
    c2 = RetrievedChunk("c2", 1, "a.pdf", 1, 2, 1, "Hybrid retrieval fuses BM25 and dense cosine embeddings via RRF!", 0.89)
    c3 = RetrievedChunk("c3", 2, "b.pdf", 1, 4, 0, "Tesseract OCR handles scanned image-only PDF pages at 200 DPI.", 0.78)
    unique = deduplicate_chunks([c1, c2, c3], max_jaccard=0.88)
    assert [c.chunk_id for c in unique] == ["c1", "c3"]


def test_cross_encoder_reranker_and_graceful_fallback(tmp_path: Path):
    embedder = DeterministicTestEmbedder()
    store = VectorStore(persist_dir=tmp_path / "rerank_chroma", collection_name="rerank_test")
    chunker = TextChunker(chunk_size=300, chunk_overlap=20)
    chunks = chunker.chunk_pages(
        [
            PageText(1, "General overview of databases and storage engines."),
            PageText(2, "Exact formula for BM25 Okapi term frequency saturation parameter k1."),
        ],
        document_id=1,
        document_name="ir.pdf",
        project_id=1,
    )
    store.add_chunks(chunks, embedder.embed_texts([c.text for c in chunks]))

    class FakeReranker:
        def rerank(self, query: str, cands: list[RetrievedChunk]) -> list[RetrievedChunk]:
            return sorted(cands, key=lambda c: ("saturation" in c.text.lower()), reverse=True)

    retriever = SemanticRetriever(
        embedding_manager=embedder,
        vector_store=store,
        enable_reranker=True,
        reranker=FakeReranker(),
    )
    res = retriever.retrieve("databases storage", top_k=2)
    assert res.reranked is True
    assert "saturation" in res.chunks[0].text.lower()

    class BrokenReranker:
        def rerank(self, query: str, cands: list[RetrievedChunk]) -> list[RetrievedChunk]:
            raise RuntimeError("Reranker cache missing offline")

    fallback_retriever = SemanticRetriever(
        embedding_manager=embedder,
        vector_store=store,
        enable_reranker=True,
        reranker=BrokenReranker(),
    )
    fb_res = fallback_retriever.retrieve("databases storage", top_k=2)
    assert fb_res.reranked is False
    assert len(fb_res.chunks) == 2


def test_hybrid_retrieval_ranks_exact_acronyms_and_datasets_via_bm25_rrf(tmp_path: Path):
    # Use a zeroed/constant embedder so dense search cannot distinguish documents;
    # BM25 + RRF must surface exact technical terms like "MS MARCO", "tf-idf", "BM25".
    class ConstantEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    store = VectorStore(persist_dir=tmp_path / "hybrid_chroma", collection_name="hybrid_test")
    chunker = TextChunker(chunk_size=500, chunk_overlap=50)
    c1 = chunker.chunk_pages(
        [PageText(page_number=2, text="We evaluate BM25 and tf-idf baselines on the MS MARCO passage ranking dataset.")],
        document_id=1,
        document_name="bm25_paper.pdf",
        project_id=1,
    )
    c2 = chunker.chunk_pages(
        [PageText(page_number=1, text="Convolutional image classification networks on CIFAR-10 benchmarks.")],
        document_id=2,
        document_name="vision_paper.pdf",
        project_id=1,
    )
    all_chunks = c1 + c2
    embedder = ConstantEmbedder()
    store.add_chunks(all_chunks, embedder.embed_texts([c.text for c in all_chunks]))

    retriever = SemanticRetriever(embedding_manager=embedder, vector_store=store)
    res = retriever.retrieve("MS MARCO tf-idf BM25", top_k=2, mode="hybrid")

    assert res.retrieval_mode == "hybrid"
    assert len(res.chunks) == 2
    assert res.chunks[0].document_name == "bm25_paper.pdf"
    assert res.chunks[0].page_number == 2
    assert res.chunks[0].similarity > 0.2


def test_smart_metadata_extraction_parses_authors_title_year_without_pdf_meta(tmp_path: Path):
    pdf_path = tmp_path / "no_meta_paper.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "arXiv:2305.12345v1 [cs.CL] 2023", fontsize=9)
    page.insert_text((50, 90), "Hybrid Neural Retrieval for Academic QA", fontsize=18)
    page.insert_text((50, 125), "Aarav Mehta1, Priya Nair2, and Rohan Kulkarni1", fontsize=11)
    page.insert_text((50, 145), "Department of Computer Science, IIT Bombay", fontsize=10)
    page.insert_text((50, 162), "aarav@iitb.ac.in", fontsize=10)
    page.insert_text(
        (50, 195),
        "Abstract\nThis paper combines BM25 and dense vectors for citation-grounded QA.",
        fontsize=10,
    )
    doc.save(str(pdf_path))
    doc.close()

    extracted = PDFProcessor().extract(pdf_path)
    assert "Hybrid Neural Retrieval for Academic QA" in extracted.title
    assert "Aarav Mehta" in extracted.authors
    assert "Priya Nair" in extracted.authors
    assert "Rohan Kulkarni" in extracted.authors
    assert "IIT Bombay" not in extracted.authors
    assert extracted.publication_year == "2023"


def test_smart_metadata_llm_fallback_populates_missing_fields(tmp_path: Path):
    pdf_path = tmp_path / "llm_meta.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Short Study\nwritten during summer workshop\nAbstract\nTest text.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    mock_llm = LLMService(
        provider=MockLLMProvider(
            json.dumps({"title": "Short Study", "authors": "Elena Vance", "publication_year": "2024"})
        )
    )
    extracted = PDFProcessor(llm_service=mock_llm).extract(pdf_path)
    assert extracted.title == "Short Study"
    assert extracted.authors == "Elena Vance"
    assert extracted.publication_year == "2024"


def test_math_postprocessing_table_extraction_and_report_rendering(tmp_path: Path):
    # 1. Fragmented math and hyphenated words rejoin cleanly
    raw_fragmented = "We propose a retriev-\nal score:\nE\n=\nm\n*\nc\n^2\nNext paragraph."
    cleaned = PDFProcessor.postprocess_extracted_text(raw_fragmented)
    assert "retrieval score:" in cleaned
    assert "E = m * c^2" in cleaned

    # 2. Vector table drawn in PyMuPDF is extracted as a structured Markdown pipe table
    pdf_path = tmp_path / "table_paper.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 45), "Experimental Results", fontsize=14)
    # Draw a 3x3 grid table
    x_cols = [50, 180, 310, 440]
    y_rows = [70, 95, 120, 145]
    for y in y_rows:
        page.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        page.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    cells = [
        ["Model", "Dataset", "MRR@10"],
        ["BM25", "MS MARCO", "0.184"],
        ["Hybrid RRF", "MS MARCO", "0.372"],
    ]
    for r_idx, row in enumerate(cells):
        for c_idx, val in enumerate(row):
            page.insert_text((x_cols[c_idx] + 6, y_rows[r_idx] + 17), val, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    extracted = PDFProcessor().extract(pdf_path)
    p1_text = extracted.pages[0].text
    assert "| Model | Dataset | MRR@10 |" in p1_text
    assert "| Hybrid RRF | MS MARCO | 0.372 |" in p1_text

    # 3. ExportService converts Markdown pipe tables inside report sections to PDF & DOCX cleanly
    report = StructuredReport(
        title="Literature Review Draft",
        report_type="Literature Review",
        project_name="IR Benchmark",
        document_names=["table_paper.pdf"],
        sections=[("Benchmark Table", p1_text)],
        references=["[1] Author (2024). \"Table Paper\"."],
    )
    pdf_bytes = ExportService.to_pdf_bytes(report)
    docx_bytes = ExportService.to_docx_bytes(report)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(docx_bytes) > 500
