"""Shared pytest fixtures for ScholarSync AI tests."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Iterable

import pymupdf as fitz
import pytest
from PIL import Image, ImageDraw

from services.llm_service import LLMResponse


class DeterministicTestEmbedder:
    """Fast deterministic bag-of-words / trigram embedder for offline unit tests."""

    dimension = 128

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[a-z0-9]{2,}", (query or "").lower())
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class MockLLMProvider:
    """Mock LLM provider returning scripted or callable-driven responses without API credits."""

    def __init__(self, responder) -> None:
        self.responder = responder
        self.calls: list[dict] = []

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        text = self.responder(prompt, system_prompt) if callable(self.responder) else str(self.responder)
        return LLMResponse(text=text, model="mock-gemini", provider="mock", success=True)


def create_sample_pdf(path: Path, pages_text: list[str], title: str = "", author: str = "") -> Path:
    doc = fitz.open()
    if title or author:
        doc.set_metadata({"title": title, "author": author, "creationDate": "D:20240501120000Z"})
    for txt in pages_text:
        page = doc.new_page()
        page.insert_text((50, 60), txt, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def create_scanned_image_pdf(path: Path, text_on_image: str = "Scanned OCR Paper Content") -> Path:
    img = Image.new("RGB", (900, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 80), text_on_image, fill=(0, 0, 0))
    img_path = path.with_suffix(".png")
    img.save(str(img_path))

    doc = fitz.open()
    page = doc.new_page(width=900, height=300)
    page.insert_image(fitz.Rect(0, 0, 900, 300), filename=str(img_path))
    doc.save(str(path))
    doc.close()
    img_path.unlink(missing_ok=True)
    return path


@pytest.fixture
def sample_research_pdfs(tmp_path: Path) -> list[Path]:
    p1 = create_sample_pdf(
        tmp_path / "rag_healthcare_2024.pdf",
        pages_text=[
            (
                "Clinical RAG Framework\n"
                "Abstract\n"
                "This paper introduces MediRAG for clinical question answering using dense retrieval.\n"
                "1. Introduction\n"
                "Hallucinations in medical LLMs pose safety risks. We evaluate on PubMedQA."
            ),
            (
                "3. Methodology\n"
                "We chunk clinical guidelines into 1000-character segments and index them in ChromaDB.\n"
                "4. Experimental Results\n"
                "MediRAG achieved 86.4% accuracy on PubMedQA. Limitations include reliance on English guidelines."
            ),
        ],
        title="Clinical RAG Framework",
        author="A. Sharma",
    )
    p2 = create_sample_pdf(
        tmp_path / "hybrid_search_2023.pdf",
        pages_text=[
            (
                "Hybrid Retrieval for Scientific Literature\n"
                "Abstract\n"
                "We combine BM25 lexical matching with MiniLM semantic embeddings.\n"
                "1. Introduction\n"
                "Pure keyword search misses paraphrases in biomedical abstracts."
            ),
            (
                "3. Experimental Results\n"
                "Hybrid retrieval reached 79.2% accuracy on PubMedQA and 0.81 Recall@5.\n"
                "5. Conclusion and Future Work\n"
                "Future work should examine multilingual corpora and scanned clinical notes."
            ),
        ],
        title="Hybrid Retrieval for Scientific Literature",
        author="B. Patel",
    )
    return [p1, p2]
