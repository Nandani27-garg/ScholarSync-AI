"""Page-preserving text chunker for research documents."""

from __future__ import annotations

from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_config
from core.pdf_processor import PDFProcessor
from database.models import PageText, TextChunk


class TextChunker:
    """Splits extracted PDF pages into overlapping chunks while preserving page metadata."""

    def __init__(self, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None) -> None:
        cfg = get_config()
        self.chunk_size = chunk_size if chunk_size is not None else cfg.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap
        if self.chunk_overlap >= self.chunk_size:
            self.chunk_overlap = max(0, self.chunk_size // 5)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
            length_function=len,
        )

    def chunk_pages(
        self,
        pages: list[PageText],
        document_id: int,
        document_name: str,
        project_id: Optional[int] = None,
    ) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        global_idx = 0
        for page in pages:
            text = PDFProcessor.normalize_unicode_and_math((page.text or "").strip())
            if not text:
                continue
            pieces = self._splitter.split_text(text)
            for piece in pieces:
                cleaned = piece.strip()
                if not cleaned:
                    continue
                chunk_id = f"doc{document_id}_p{page.page_number}_c{global_idx}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        document_name=document_name,
                        project_id=project_id,
                        page_number=page.page_number,
                        chunk_index=global_idx,
                        text=cleaned,
                        used_ocr=page.used_ocr,
                    )
                )
                global_idx += 1
        return chunks
