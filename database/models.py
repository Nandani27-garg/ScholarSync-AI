"""Data models for ScholarSync AI persistence and domain objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ResearchProject:
    id: Optional[int]
    name: str
    description: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass
class DocumentRecord:
    id: Optional[int]
    project_id: Optional[int]
    original_filename: str
    stored_filename: str
    file_path: str
    file_hash: str
    file_size_bytes: int
    page_count: int = 0
    status: str = "pending"
    error_message: str = ""
    ocr_pages_count: int = 0
    chunk_count: int = 0
    created_at: str = ""
    updated_at: str = ""
    title: str = ""
    authors: str = ""
    publication_year: str = ""
    abstract: str = ""
    extracted_text_path: str = ""


@dataclass
class PageText:
    page_number: int
    text: str
    used_ocr: bool = False
    char_count: int = 0
    error: str = ""


@dataclass
class TextChunk:
    chunk_id: str
    document_id: int
    document_name: str
    project_id: Optional[int]
    page_number: int
    chunk_index: int
    text: str
    used_ocr: bool = False


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: int
    document_name: str
    project_id: Optional[int]
    page_number: int
    chunk_index: int
    text: str
    similarity: float
    used_ocr: bool = False


@dataclass
class Citation:
    document_id: int
    document_name: str
    page_number: int
    chunk_id: str
    passage: str
    similarity: float
    verified_on_page: bool = False
    verification_note: str = ""


@dataclass
class VerificationReport:
    overall_status: str  # Supported | Partially Supported | Insufficient Evidence | Conflicting Evidence
    supported_claims: list[dict[str, Any]] = field(default_factory=list)
    unsupported_claims: list[dict[str, Any]] = field(default_factory=list)
    conflicting_evidence: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
