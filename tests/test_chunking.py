"""Tests for page-preserving text chunking."""

from __future__ import annotations

from core.text_chunker import TextChunker
from database.models import PageText


def test_chunking_preserves_page_numbers_and_metadata():
    long_p1 = ("Neural retrieval improves grounding in academic QA. " * 40).strip()
    long_p2 = ("Experimental evaluation shows higher Recall@5 on benchmarks. " * 25).strip()
    pages = [
        PageText(page_number=1, text=long_p1, used_ocr=False, char_count=len(long_p1)),
        PageText(page_number=2, text=long_p2, used_ocr=True, char_count=len(long_p2)),
    ]

    chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.chunk_pages(
        pages=pages,
        document_id=7,
        document_name="paper_seven.pdf",
        project_id=3,
    )

    assert len(chunks) >= 3
    p1_chunks = [c for c in chunks if c.page_number == 1]
    p2_chunks = [c for c in chunks if c.page_number == 2]
    assert len(p1_chunks) >= 2
    assert len(p2_chunks) >= 1

    for c in chunks:
        assert c.document_id == 7
        assert c.document_name == "paper_seven.pdf"
        assert c.project_id == 3
        assert len(c.text) <= 1000
        assert c.chunk_id.startswith("doc7_p")

    assert all(c.used_ocr is False for c in p1_chunks)
    assert all(c.used_ocr is True for c in p2_chunks)
