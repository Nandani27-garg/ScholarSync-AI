"""Tests for resilient Gemini retries/fallback, Hybrid BM25+Vector retrieval, smart metadata, and table/math formatting."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf as fitz

from core.pdf_processor import PDFProcessor
from core.retrieval import SemanticRetriever
from core.text_chunker import TextChunker
from core.vector_store import VectorStore
from database.models import PageText
from services.export_service import ExportService
from services.llm_service import GeminiProvider, LLMService
from services.report_service import StructuredReport
from tests.conftest import DeterministicTestEmbedder, MockLLMProvider


def test_gemini_provider_retries_with_backoff_and_falls_back():
    sleeps: list[float] = []
    calls: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: str, config):
            calls.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("503 UNAVAILABLE: model overloaded")
            return SimpleNamespace(text="Fallback answer succeeded")

    provider = GeminiProvider(
        api_key="AIzaDummyTestKey12345",
        model="gemini-3.5-flash-lite",
        fallback_models=("gemini-2.5-flash-lite",),
        max_retries=3,
        base_delay=0.5,
        sleep_fn=sleeps.append,
        client_factory=lambda key: SimpleNamespace(models=FakeModels()),
    )
    resp = provider.generate("test prompt")

    assert resp.success is True
    assert resp.model == "gemini-2.5-flash-lite"
    assert resp.fallback_used is True
    assert resp.text == "Fallback answer succeeded"
    # 3 attempts on primary (2 backoff sleeps: 0.5, 1.0) + 1 attempt on fallback = 4 calls
    assert calls.count("gemini-3.5-flash-lite") == 3
    assert calls.count("gemini-2.5-flash-lite") == 1
    assert sleeps == [0.5, 1.0]


def test_gemini_provider_retries_transient_429_and_recovers_on_same_model():
    sleeps: list[float] = []
    attempt_counter = {"n": 0}

    class FakeModels:
        def generate_content(self, model: str, contents: str, config):
            attempt_counter["n"] += 1
            if attempt_counter["n"] < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return SimpleNamespace(text="Recovered after 429")

    provider = GeminiProvider(
        api_key="AIzaDummyTestKey12345",
        model="gemini-3.5-flash-lite",
        max_retries=3,
        base_delay=0.25,
        sleep_fn=sleeps.append,
        client_factory=lambda key: SimpleNamespace(models=FakeModels()),
    )
    resp = provider.generate("test")
    assert resp.success is True
    assert resp.fallback_used is False
    assert resp.attempts == 3
    assert sleeps == [0.25, 0.5]


def test_gemini_provider_does_not_leak_key_on_401():
    calls: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: str, config):
            calls.append(model)
            raise RuntimeError("401 API_KEY_INVALID AIzaSecretShouldBeRedacted123456")

    provider = GeminiProvider(
        api_key="AIzaSecretShouldBeRedacted123456",
        model="gemini-3.5-flash-lite",
        fallback_models=("gemini-2.5-flash-lite",),
        max_retries=3,
        base_delay=0.1,
        sleep_fn=lambda _: None,
        client_factory=lambda key: SimpleNamespace(models=FakeModels()),
    )
    resp = provider.generate("test")
    assert resp.success is False
    assert resp.error_type == "invalid_key"
    assert len(calls) == 1
    assert "AIzaSecretShouldBeRedacted123456" not in resp.error_message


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
