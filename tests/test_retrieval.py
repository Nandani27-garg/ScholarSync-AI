"""Tests for vector storage, semantic retrieval, filtering, and document deletion."""

from __future__ import annotations

from pathlib import Path

from core.retrieval import SemanticRetriever
from core.text_chunker import TextChunker
from core.vector_store import VectorStore
from database.db_manager import DatabaseManager
from database.models import PageText
from services.document_service import DocumentService
from tests.conftest import DeterministicTestEmbedder, create_sample_pdf


def test_vector_store_and_semantic_retrieval_filtering(tmp_path: Path):
    embedder = DeterministicTestEmbedder()
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
    chunker = TextChunker(chunk_size=500, chunk_overlap=50)

    chunks_1 = chunker.chunk_pages(
        [PageText(page_number=1, text="MediRAG reduces clinical hallucination using PubMedQA evidence.")],
        document_id=1,
        document_name="medirag.pdf",
        project_id=10,
    )
    chunks_2 = chunker.chunk_pages(
        [PageText(page_number=3, text="Solar photovoltaic inverter efficiency improves under MPPT control.")],
        document_id=2,
        document_name="solar.pdf",
        project_id=20,
    )

    all_chunks = chunks_1 + chunks_2
    embs = embedder.embed_texts([c.text for c in all_chunks])
    assert store.add_chunks(all_chunks, embs) == 2
    assert store.count() == 2

    retriever = SemanticRetriever(embedding_manager=embedder, vector_store=store)
    res = retriever.retrieve("clinical hallucination PubMedQA", top_k=2)
    assert len(res.chunks) == 2
    assert res.chunks[0].document_name == "medirag.pdf"
    assert res.chunks[0].page_number == 1
    assert res.chunks[0].similarity >= res.chunks[1].similarity

    # Project filter
    proj_res = retriever.retrieve("efficiency inverter", top_k=5, project_id=20)
    assert len(proj_res.chunks) == 1
    assert proj_res.chunks[0].document_name == "solar.pdf"

    # Deletion removes vectors cleanly
    store.delete_document(1)
    assert store.count() == 1


def test_document_service_deduplication_and_deletion(tmp_path: Path):
    from config import AppConfig

    cfg = AppConfig(
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        chroma_dir=tmp_path / "data" / "chroma",
        exports_dir=tmp_path / "data" / "exports",
        evaluations_dir=tmp_path / "data" / "evaluations",
        db_path=tmp_path / "data" / "test.db",
    )
    db = DatabaseManager(cfg.db_path)
    embedder = DeterministicTestEmbedder()
    store = VectorStore(persist_dir=cfg.chroma_dir, collection_name="doc_svc_test")
    svc = DocumentService(db=db, config=cfg, embedding_manager=embedder, vector_store=store)

    pdf_path = create_sample_pdf(
        tmp_path / "upload_one.pdf",
        pages_text=["Abstract\nTransformer attention mechanism for biomedical retrieval."],
    )
    pdf_bytes = pdf_path.read_bytes()

    r1 = svc.ingest_pdf_bytes("upload_one.pdf", pdf_bytes, project_id=1)
    assert r1["status"] == "indexed"
    assert store.count() >= 1

    # Duplicate upload should be detected via SHA-256 hash
    r2 = svc.ingest_pdf_bytes("upload_one_copy.pdf", pdf_bytes, project_id=1)
    assert r2["status"] == "duplicate"

    # Deleting document cleans DB + ChromaDB + file on disk
    svc.delete_document(r1["document_id"])
    assert db.get_document(r1["document_id"]) is None
    assert store.count() == 0
