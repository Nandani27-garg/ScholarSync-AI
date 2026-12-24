"""Document ingestion, deduplication, reprocessing, and deletion service."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Callable, Optional

from config import AppConfig, get_config
from core.embedding_manager import EmbeddingManager
from core.pdf_processor import PDFProcessor
from core.text_chunker import TextChunker
from core.vector_store import VectorStore
from database.db_manager import DatabaseManager


def sanitize_filename(filename: str) -> str:
    base = Path(filename or "document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned or 'document'}.pdf"
    return cleaned[:150]


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DocumentService:
    """Coordinates PDF upload validation, extraction/OCR, chunking, embedding, and persistence."""

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        config: Optional[AppConfig] = None,
        pdf_processor: Optional[PDFProcessor] = None,
        chunker: Optional[TextChunker] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
        vector_store: Optional[VectorStore] = None,
        llm_service: Optional[Any] = None,
    ) -> None:
        self.config = config or get_config()
        self.config.ensure_directories()
        self.db = db or DatabaseManager(
            self.config.db_path,
            database_url=self.config.database_url,
            user_id=self.config.workspace_user_id,
        )
        has_custom_mock = bool(llm_service is not None and getattr(llm_service, "_custom_provider", None) is not None)
        meta_llm = llm_service if (has_custom_mock or getattr(self.config, "llm_metadata_extraction", False)) else None
        self.pdf_processor = pdf_processor or PDFProcessor(llm_service=meta_llm)
        self.chunker = chunker or TextChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self.embedding_manager = embedding_manager or EmbeddingManager(self.config.embedding_model)
        self.vector_store = vector_store or VectorStore(
            persist_dir=self.config.chroma_dir,
            collection_name=self.config.chroma_collection,
            backend=self.config.vector_store_backend,
            database_url=self.config.pgvector_url,
            table_name=self.config.pgvector_table,
            embedding_dim=self.config.embedding_dim,
            user_id=self.config.workspace_user_id,
        )

    def ingest_pdf_bytes(
        self,
        filename: str,
        file_bytes: bytes,
        project_id: Optional[int] = None,
        force_ocr: bool = False,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> dict:
        def _progress(msg: str, pct: float) -> None:
            if progress_cb:
                progress_cb(msg, pct)

        safe_name = sanitize_filename(filename)
        _progress(f"Validating {safe_name}...", 0.1)

        is_valid, err = PDFProcessor.validate_pdf_bytes(file_bytes, max_mb=self.config.max_upload_mb)
        if not is_valid:
            return {"status": "error", "filename": safe_name, "message": err}

        file_hash = compute_sha256(file_bytes)
        existing = self.db.get_document_by_hash(file_hash)
        if existing:
            return {
                "status": "duplicate",
                "filename": safe_name,
                "document_id": existing["id"],
                "message": f"Duplicate file detected (matches '{existing['original_filename']}').",
            }

        stored_name = f"{file_hash[:12]}_{safe_name}"
        dest_path = (self.config.uploads_dir / stored_name).resolve()
        if self.config.uploads_dir.resolve() not in dest_path.parents:
            return {"status": "error", "filename": safe_name, "message": "Invalid destination path."}

        dest_path.write_bytes(file_bytes)
        doc_id = self.db.create_document(
            project_id=project_id,
            original_filename=safe_name,
            stored_filename=stored_name,
            file_path=str(dest_path),
            file_hash=file_hash,
            file_size_bytes=len(file_bytes),
            status="processing",
        )

        return self._process_document(
            doc_id=doc_id,
            pdf_path=dest_path,
            original_filename=safe_name,
            project_id=project_id,
            force_ocr=force_ocr,
            progress_cb=progress_cb,
        )

    def _process_document(
        self,
        doc_id: int,
        pdf_path: Path,
        original_filename: str,
        project_id: Optional[int],
        force_ocr: bool = False,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> dict:
        def _progress(msg: str, pct: float) -> None:
            if progress_cb:
                progress_cb(msg, pct)

        try:
            _progress(f"Extracting text & running OCR fallback for {original_filename}...", 0.3)
            extracted = self.pdf_processor.extract(pdf_path, force_ocr=force_ocr)
            extracted_json_path = self.config.processed_dir / f"doc_{doc_id}_pages.json"
            self.pdf_processor.save_extracted_pages(extracted, extracted_json_path)
            pages_json_blob = self.pdf_processor.serialize_pages_json(extracted.pages)

            _progress(f"Chunking pages for {original_filename}...", 0.55)
            chunks = self.chunker.chunk_pages(
                pages=extracted.pages,
                document_id=doc_id,
                document_name=original_filename,
                project_id=project_id,
            )

            if not chunks:
                err_msg = (
                    "No extractable text found in PDF. If this is a scanned PDF, ensure Tesseract OCR "
                    "is installed and configured in Settings."
                )
                self.db.update_document_processing(
                    document_id=doc_id,
                    status="failed",
                    page_count=extracted.page_count,
                    ocr_pages_count=extracted.ocr_pages_count,
                    chunk_count=0,
                    error_message=err_msg,
                    title=extracted.title,
                    authors=extracted.authors,
                    publication_year=extracted.publication_year,
                    abstract=extracted.abstract,
                    extracted_text_path=str(extracted_json_path),
                )
                return {"status": "error", "document_id": doc_id, "filename": original_filename, "message": err_msg}

            _progress(f"Generating embeddings for {len(chunks)} chunks...", 0.75)
            embeddings = self.embedding_manager.embed_texts([c.text for c in chunks])

            _progress(f"Indexing {len(chunks)} chunks into vector store...", 0.9)
            self.vector_store.add_chunks(chunks, embeddings)

            self.db.update_document_processing(
                document_id=doc_id,
                status="indexed",
                page_count=extracted.page_count,
                ocr_pages_count=extracted.ocr_pages_count,
                chunk_count=len(chunks),
                error_message="; ".join(extracted.warnings[:3]),
                title=extracted.title,
                authors=extracted.authors,
                publication_year=extracted.publication_year,
                abstract=extracted.abstract,
                extracted_text_path=str(extracted_json_path),
                pages_json=pages_json_blob,
            )
            _progress("Completed!", 1.0)
            return {
                "status": "indexed",
                "document_id": doc_id,
                "filename": original_filename,
                "page_count": extracted.page_count,
                "ocr_pages_count": extracted.ocr_pages_count,
                "chunk_count": len(chunks),
                "warnings": extracted.warnings,
                "message": f"Indexed {len(chunks)} chunks across {extracted.page_count} page(s).",
            }
        except Exception as exc:
            self.db.update_document_processing(
                document_id=doc_id,
                status="failed",
                error_message=str(exc)[:400],
            )
            return {
                "status": "error",
                "document_id": doc_id,
                "filename": original_filename,
                "message": f"Processing failed: {exc}",
            }

    def reprocess_document(
        self,
        document_id: int,
        force_ocr: bool = False,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> dict:
        doc = self.db.get_document(document_id)
        if not doc:
            return {"status": "error", "message": "Document not found."}
        pdf_path = Path(doc["file_path"])
        if not pdf_path.exists():
            return {"status": "error", "message": "Original PDF file missing from disk."}
        self.vector_store.delete_document(document_id)
        return self._process_document(
            doc_id=document_id,
            pdf_path=pdf_path,
            original_filename=doc["original_filename"],
            project_id=doc.get("project_id"),
            force_ocr=force_ocr,
            progress_cb=progress_cb,
        )

    def reprocess_all_documents(
        self,
        force_ocr: bool = False,
        project_id: Optional[int] = None,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> list[dict]:
        docs = self.db.list_documents(project_id=project_id)
        if not docs:
            return []
        total = len(docs)
        results: list[dict] = []
        for idx, doc in enumerate(docs):
            fname = doc["original_filename"]

            def _sub_cb(msg: str, frac: float, i: int = idx, name: str = fname) -> None:
                if progress_cb:
                    progress_cb(f"[{i + 1}/{total}] {name}: {msg}", min(1.0, (i + frac) / total))

            res = self.reprocess_document(doc["id"], force_ocr=force_ocr, progress_cb=_sub_cb)
            results.append(res)
        if progress_cb:
            progress_cb("Completed metadata refresh and re-indexing.", 1.0)
        return results

    def move_document_to_project(self, document_id: int, project_id: Optional[int]) -> None:
        self.db.update_document_project(document_id, project_id)
        self.vector_store.update_document_project(document_id, project_id)

    def delete_document(self, document_id: int) -> None:
        doc = self.db.get_document(document_id)
        self.vector_store.delete_document(document_id)
        if doc:
            for p_str in (doc.get("file_path"), doc.get("extracted_text_path")):
                if p_str:
                    p = Path(p_str)
                    if p.exists() and p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass
        self.db.delete_document(document_id)
