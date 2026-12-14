"""Page-wise citation extraction and verification against extracted PDF pages."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from core.pdf_processor import PDFProcessor
from database.db_manager import DatabaseManager
from database.models import Citation, RetrievedChunk


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _token_overlap_ratio(needle: str, haystack: str) -> float:
    n_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", _normalize(needle))}
    if not n_tokens:
        return 0.0
    h_tokens = set(re.findall(r"[a-z0-9]{3,}", _normalize(haystack)))
    if not h_tokens:
        return 0.0
    return len(n_tokens & h_tokens) / len(n_tokens)


class CitationManager:
    """Extracts, attaches, and verifies page-wise citations against actual page text."""

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self.db = db

    def _load_page_text(self, document_id: int, page_number: int) -> str:
        if not self.db or document_id <= 0:
            return ""
        doc = self.db.get_document(document_id)
        if not doc:
            return ""
        extracted_path = doc.get("extracted_text_path") or ""
        if not extracted_path or not Path(extracted_path).exists():
            return ""
        pages = PDFProcessor.load_extracted_pages(extracted_path)
        for p in pages:
            if p.page_number == page_number:
                return p.text
        return ""

    def build_citations(self, chunks: list[RetrievedChunk]) -> list[Citation]:
        citations: list[Citation] = []
        seen: set[tuple[int, int, str]] = set()
        page_cache: dict[tuple[int, int], str] = {}

        for chunk in chunks:
            key = (chunk.document_id, chunk.page_number, chunk.chunk_id)
            if key in seen:
                continue
            seen.add(key)

            cache_key = (chunk.document_id, chunk.page_number)
            if cache_key not in page_cache:
                page_cache[cache_key] = self._load_page_text(chunk.document_id, chunk.page_number)

            page_text = page_cache[cache_key]
            if page_text:
                norm_chunk = _normalize(chunk.text)
                norm_page = _normalize(page_text)
                snippet = norm_chunk[:120]
                exact_match = snippet in norm_page if snippet else False
                overlap = _token_overlap_ratio(chunk.text, page_text)
                verified = exact_match or overlap >= 0.75
                note = (
                    "Passage verified on cited page."
                    if verified
                    else f"Low text match ({overlap:.0%}) on cited page; manual review advised."
                )
            else:
                # Extracted JSON not attached (e.g. unit test without DB); mark unverified against raw page
                verified = False
                note = "Page text file unavailable for independent page check; sourced from indexed chunk."

            citations.append(
                Citation(
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    chunk_id=chunk.chunk_id,
                    passage=chunk.text,
                    similarity=chunk.similarity,
                    verified_on_page=verified,
                    verification_note=note,
                )
            )
        return citations

    @staticmethod
    def extract_referenced_pages(answer_text: str) -> list[tuple[str, int]]:
        """Parse citation mentions like [paper.pdf, p. 3] or (paper.pdf, page 3) from answer text."""
        patterns = [
            r"\[([^\]\n,;]+?),\s*(?:p\.|pp\.|page)\s*(\d+)\]",
            r"\(([^\)\n,;]+?),\s*(?:p\.|pp\.|page)\s*(\d+)\)",
            r"([A-Za-z0-9_\-\.]+\.pdf)\s*\((?:p\.|page)\s*(\d+)\)",
        ]
        found: list[tuple[str, int]] = []
        for pat in patterns:
            for m in re.finditer(pat, answer_text or "", flags=re.IGNORECASE):
                doc_name = m.group(1).strip()
                try:
                    page_num = int(m.group(2))
                except ValueError:
                    continue
                found.append((doc_name, page_num))
        # Deduplicate preserving order
        dedup: list[tuple[str, int]] = []
        for item in found:
            if item not in dedup:
                dedup.append(item)
        return dedup

    def audit_answer_citations(
        self, answer_text: str, retrieved_chunks: list[RetrievedChunk]
    ) -> dict[str, Any]:
        """Verify that every citation mentioned in the answer matches retrieved context."""
        referenced = self.extract_referenced_pages(answer_text)
        allowed_pairs = {
            (c.document_name.lower(), int(c.page_number)) for c in retrieved_chunks
        }
        valid_refs: list[dict[str, Any]] = []
        unverified_refs: list[dict[str, Any]] = []

        for doc_name, page_num in referenced:
            lower_name = doc_name.lower()
            matched = any(
                (lower_name == allowed_doc or lower_name in allowed_doc or allowed_doc in lower_name)
                and page_num == allowed_page
                for allowed_doc, allowed_page in allowed_pairs
            )
            entry = {"document_name": doc_name, "page_number": page_num}
            if matched:
                valid_refs.append(entry)
            else:
                unverified_refs.append(entry)

        return {
            "referenced_count": len(referenced),
            "valid_citations": valid_refs,
            "unverified_citations": unverified_refs,
            "citations_as_dicts": [asdict(c) for c in self.build_citations(retrieved_chunks)],
        }
