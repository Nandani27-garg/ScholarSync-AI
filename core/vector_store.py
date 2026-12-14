"""Persistent ChromaDB vector store for document chunks and metadata."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import chromadb

from config import get_config
from database.models import RetrievedChunk, TextChunk

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages persistent ChromaDB storage using cosine distance."""

    def __init__(
        self,
        persist_dir: Optional[Path | str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        cfg = get_config()
        self.persist_dir = Path(persist_dir) if persist_dir else cfg.chroma_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or cfg.chroma_collection
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    def has_document_chunks(self, document_id: int) -> bool:
        res = self._collection.get(where={"document_id": int(document_id)}, limit=1)
        return bool(res and res.get("ids"))

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings lengths must match.")

        # Ensure idempotency per document by removing any stale chunks first
        doc_ids = {int(c.document_id) for c in chunks}
        for doc_id in doc_ids:
            self.delete_document(doc_id)

        batch_size = 200
        added = 0
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embs = embeddings[start : start + batch_size]
            ids = [c.chunk_id for c in batch_chunks]
            documents = [c.text for c in batch_chunks]
            metadatas = [
                {
                    "chunk_id": c.chunk_id,
                    "document_id": int(c.document_id),
                    "document_name": c.document_name,
                    "project_id": int(c.project_id) if c.project_id is not None else -1,
                    "page_number": int(c.page_number),
                    "chunk_index": int(c.chunk_index),
                    "used_ocr": bool(c.used_ocr),
                }
                for c in batch_chunks
            ]
            self._collection.upsert(
                ids=ids,
                embeddings=batch_embs,
                documents=documents,
                metadatas=metadatas,
            )
            added += len(batch_chunks)
        return added

    def delete_document(self, document_id: int) -> None:
        try:
            self._collection.delete(where={"document_id": int(document_id)})
        except Exception as exc:
            logger.warning("Failed deleting vectors for document %s: %s", document_id, exc)

    def update_document_project(self, document_id: int, project_id: Optional[int]) -> None:
        res = self._collection.get(where={"document_id": int(document_id)}, include=["metadatas"])
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        if not ids:
            return
        new_pid = int(project_id) if project_id is not None else -1
        updated_metas = []
        for m in metas:
            copy_m = dict(m)
            copy_m["project_id"] = new_pid
            updated_metas.append(copy_m)
        self._collection.update(ids=ids, metadatas=updated_metas)

    def _build_where_filter(
        self,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        if document_ids:
            doc_int_ids = [int(d) for d in document_ids]
            if len(doc_int_ids) == 1:
                return {"document_id": doc_int_ids[0]}
            return {"document_id": {"$in": doc_int_ids}}
        if project_id is not None:
            return {"project_id": int(project_id)}
        return None

    def get_chunks(
        self,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        if self.count() == 0:
            return []
        where_filter = self._build_where_filter(document_ids=document_ids, project_id=project_id)
        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if where_filter is not None:
            kwargs["where"] = where_filter
        try:
            res = self._collection.get(**kwargs)
        except Exception as exc:
            logger.error("VectorStore get_chunks failed: %s", exc)
            return []

        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        out: list[RetrievedChunk] = []
        for cid, text, meta in zip(ids, docs, metas):
            pid = meta.get("project_id", -1)
            out.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    document_id=int(meta.get("document_id", 0)),
                    document_name=str(meta.get("document_name", "")),
                    project_id=None if pid == -1 else int(pid),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(text),
                    similarity=0.0,
                    used_ocr=bool(meta.get("used_ocr", False)),
                )
            )
        out.sort(key=lambda c: (c.document_id, c.page_number, c.chunk_index))
        return out

    def get_document_chunks(self, document_id: int) -> list[RetrievedChunk]:
        chunks = self.get_chunks(document_ids=[int(document_id)])
        for c in chunks:
            c.similarity = 1.0
        chunks.sort(key=lambda c: (c.page_number, c.chunk_index))
        return chunks

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0:
            return []

        where_filter = self._build_where_filter(document_ids=document_ids, project_id=project_id)

        n_results = min(max(1, top_k), total)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter is not None:
            kwargs["where"] = where_filter

        try:
            res = self._collection.query(**kwargs)
        except Exception as exc:
            logger.error("VectorStore query failed: %s", exc)
            return []

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity in [0, 2]
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            pid = meta.get("project_id", -1)
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    document_id=int(meta.get("document_id", 0)),
                    document_name=str(meta.get("document_name", "")),
                    project_id=None if pid == -1 else int(pid),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(text),
                    similarity=round(sim, 4),
                    used_ocr=bool(meta.get("used_ocr", False)),
                )
            )
        return results
