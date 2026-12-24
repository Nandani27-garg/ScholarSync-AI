"""Abstracted persistent vector store supporting local ChromaDB and remote Supabase pgvector."""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from config import get_config
from database.backend import is_postgres_url, open_db_connection, sanitize_db_url
from database.models import RetrievedChunk, TextChunk

logger = logging.getLogger(__name__)

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in embedding) + "]"


class _ChromaVectorBackend:
    """Local persistent ChromaDB vector storage using cosine distance."""

    backend_name = "chroma"

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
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

    @staticmethod
    def _build_where_filter(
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
            logger.error("ChromaDB get_chunks failed: %s", exc)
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
            logger.error("ChromaDB query failed: %s", exc)
            return []

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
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


class _PgVectorBackend:
    """Remote Supabase PostgreSQL + pgvector persistent vector store with multi-user isolation."""

    backend_name = "pgvector"

    def __init__(
        self,
        database_url: str,
        collection_name: str,
        table_name: str = "document_chunks",
        embedding_dim: int = 384,
        user_id: int = 1,
        connection_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        if not connection_factory and not is_postgres_url(database_url):
            raise ValueError(
                "VECTOR_STORE_BACKEND='pgvector' requires PGVECTOR_URL or DATABASE_URL (PostgreSQL URI)."
            )
        clean_table = (table_name or "document_chunks").strip()
        if not _SAFE_IDENT_RE.match(clean_table):
            raise ValueError(f"Invalid pgvector table name: {clean_table!r}")
        self.database_url = database_url.strip()
        self.collection_name = collection_name
        self.table_name = clean_table
        self.embedding_dim = max(1, int(embedding_dim))
        self.user_id = max(1, int(user_id))
        self.connection_factory = connection_factory
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        with open_db_connection(
            backend="postgres",
            database_url=self.database_url,
            connection_factory=self.connection_factory,
        ) as conn:
            yield conn

    def _init_schema(self) -> None:
        t = self.table_name
        with self._connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {t} (
                    chunk_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL DEFAULT 1,
                    collection_name TEXT NOT NULL DEFAULT 'scholarsync_chunks',
                    document_id INTEGER NOT NULL,
                    document_name TEXT NOT NULL,
                    project_id INTEGER NOT NULL DEFAULT -1,
                    page_number INTEGER NOT NULL DEFAULT 0,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    used_ocr BOOLEAN NOT NULL DEFAULT FALSE,
                    content TEXT NOT NULL,
                    embedding VECTOR({self.embedding_dim}) NOT NULL,
                    created_at TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (user_id, collection_name, chunk_id)
                )
                """
            )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{t}_scope ON {t} (user_id, collection_name, document_id)"
            )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{t}_project ON {t} (user_id, collection_name, project_id)"
            )
            try:
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{t}_hnsw ON {t} USING hnsw (embedding vector_cosine_ops)"
                )
            except Exception as exc:
                logger.debug("Optional HNSW index skipped on %s: %s", t, exc)

    def count(self) -> int:
        with self._connection() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM {self.table_name} WHERE user_id = ? AND collection_name = ?",
                (self.user_id, self.collection_name),
            ).fetchone()
            return int(row["cnt"] if isinstance(row, dict) else row[0]) if row else 0

    def has_document_chunks(self, document_id: int) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                f"""
                SELECT 1 AS hit
                FROM {self.table_name}
                WHERE user_id = ? AND collection_name = ? AND document_id = ?
                LIMIT 1
                """,
                (self.user_id, self.collection_name, int(document_id)),
            ).fetchone()
            return row is not None

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings lengths must match.")

        doc_ids = {int(c.document_id) for c in chunks}
        for doc_id in doc_ids:
            self.delete_document(doc_id)

        now = _utc_now()
        t = self.table_name
        sql = f"""
            INSERT INTO {t} (
                chunk_id, user_id, collection_name, document_id, document_name,
                project_id, page_number, chunk_index, used_ocr, content, embedding, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?::vector, ?)
            ON CONFLICT (user_id, collection_name, chunk_id) DO UPDATE SET
                document_id = excluded.document_id,
                document_name = excluded.document_name,
                project_id = excluded.project_id,
                page_number = excluded.page_number,
                chunk_index = excluded.chunk_index,
                used_ocr = excluded.used_ocr,
                content = excluded.content,
                embedding = excluded.embedding,
                created_at = excluded.created_at
        """
        added = 0
        with self._connection() as conn:
            for chunk, emb in zip(chunks, embeddings):
                conn.execute(
                    sql,
                    (
                        chunk.chunk_id,
                        self.user_id,
                        self.collection_name,
                        int(chunk.document_id),
                        chunk.document_name,
                        int(chunk.project_id) if chunk.project_id is not None else -1,
                        int(chunk.page_number),
                        int(chunk.chunk_index),
                        bool(chunk.used_ocr),
                        chunk.text,
                        _vector_literal(emb),
                        now,
                    ),
                )
                added += 1
        return added

    def delete_document(self, document_id: int) -> None:
        try:
            with self._connection() as conn:
                conn.execute(
                    f"DELETE FROM {self.table_name} WHERE user_id = ? AND collection_name = ? AND document_id = ?",
                    (self.user_id, self.collection_name, int(document_id)),
                )
        except Exception as exc:
            logger.warning("Failed deleting pgvector rows for document %s: %s", document_id, exc)

    def update_document_project(self, document_id: int, project_id: Optional[int]) -> None:
        new_pid = int(project_id) if project_id is not None else -1
        with self._connection() as conn:
            conn.execute(
                f"""
                UPDATE {self.table_name}
                SET project_id = ?
                WHERE user_id = ? AND collection_name = ? AND document_id = ?
                """,
                (new_pid, self.user_id, self.collection_name, int(document_id)),
            )

    def _scope_clauses(
        self,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
    ) -> tuple[str, list[Any]]:
        clauses = ["user_id = ?", "collection_name = ?"]
        params: list[Any] = [self.user_id, self.collection_name]
        if document_ids:
            doc_int_ids = [int(d) for d in document_ids]
            placeholders = ", ".join("?" for _ in doc_int_ids)
            clauses.append(f"document_id IN ({placeholders})")
            params.extend(doc_int_ids)
        elif project_id is not None:
            clauses.append("project_id = ?")
            params.append(int(project_id))
        return " AND ".join(clauses), params

    def get_chunks(
        self,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        where_sql, params = self._scope_clauses(document_ids=document_ids, project_id=project_id)
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    f"""
                    SELECT chunk_id, document_id, document_name, project_id, page_number,
                           chunk_index, used_ocr, content
                    FROM {self.table_name}
                    WHERE {where_sql}
                    ORDER BY document_id ASC, page_number ASC, chunk_index ASC
                    """,
                    params,
                ).fetchall()
        except Exception as exc:
            logger.error("pgvector get_chunks failed: %s", exc)
            return []

        out: list[RetrievedChunk] = []
        for r in rows:
            pid = int(r["project_id"]) if r["project_id"] is not None else -1
            out.append(
                RetrievedChunk(
                    chunk_id=str(r["chunk_id"]),
                    document_id=int(r["document_id"]),
                    document_name=str(r["document_name"]),
                    project_id=None if pid == -1 else pid,
                    page_number=int(r["page_number"]),
                    chunk_index=int(r["chunk_index"]),
                    text=str(r["content"]),
                    similarity=0.0,
                    used_ocr=bool(r["used_ocr"]),
                )
            )
        return out

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        where_sql, scope_params = self._scope_clauses(document_ids=document_ids, project_id=project_id)
        vec_lit = _vector_literal(query_embedding)
        limit = max(1, int(top_k))
        params: list[Any] = [vec_lit] + scope_params + [vec_lit, limit]
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    f"""
                    SELECT chunk_id, document_id, document_name, project_id, page_number,
                           chunk_index, used_ocr, content,
                           (1.0 - (embedding <=> ?::vector)) AS similarity
                    FROM {self.table_name}
                    WHERE {where_sql}
                    ORDER BY embedding <=> ?::vector ASC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        except Exception as exc:
            logger.error("pgvector query failed: %s", exc)
            return []

        results: list[RetrievedChunk] = []
        for r in rows:
            pid = int(r["project_id"]) if r["project_id"] is not None else -1
            sim = max(0.0, min(1.0, float(r.get("similarity", 0.0))))
            results.append(
                RetrievedChunk(
                    chunk_id=str(r["chunk_id"]),
                    document_id=int(r["document_id"]),
                    document_name=str(r["document_name"]),
                    project_id=None if pid == -1 else pid,
                    page_number=int(r["page_number"]),
                    chunk_index=int(r["chunk_index"]),
                    text=str(r["content"]),
                    similarity=round(sim, 4),
                    used_ocr=bool(r["used_ocr"]),
                )
            )
        return results


class VectorStore:
    """Unified vector store facade supporting local ChromaDB and remote Supabase pgvector."""

    def __init__(
        self,
        persist_dir: Optional[Path | str] = None,
        collection_name: Optional[str] = None,
        backend: Optional[str] = None,
        database_url: Optional[str] = None,
        table_name: Optional[str] = None,
        embedding_dim: Optional[int] = None,
        user_id: Optional[int] = None,
        pg_connection_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        cfg = get_config()
        self.persist_dir = Path(persist_dir) if persist_dir else cfg.chroma_dir
        self.collection_name = collection_name or cfg.chroma_collection
        self.table_name = table_name or cfg.pgvector_table
        self.embedding_dim = int(embedding_dim or cfg.embedding_dim or 384)
        self.user_id = max(1, int(user_id if user_id is not None else cfg.workspace_user_id))

        # Preserve isolated local ChromaDB when tests pass persist_dir without Postgres args
        if backend is None and persist_dir is not None and database_url is None and pg_connection_factory is None:
            requested_backend = "chroma"
        else:
            requested_backend = (backend or cfg.vector_store_backend or "auto").strip().lower()

        resolved_pg_url = (
            database_url
            if database_url is not None
            else (cfg.pgvector_url or cfg.database_url)
        ).strip()
        self.database_url = resolved_pg_url

        if requested_backend == "pgvector" or (
            requested_backend == "auto" and (pg_connection_factory is not None or is_postgres_url(resolved_pg_url))
        ):
            self._backend: Any = _PgVectorBackend(
                database_url=resolved_pg_url,
                collection_name=self.collection_name,
                table_name=self.table_name,
                embedding_dim=self.embedding_dim,
                user_id=self.user_id,
                connection_factory=pg_connection_factory,
            )
        else:
            self._backend = _ChromaVectorBackend(
                persist_dir=self.persist_dir,
                collection_name=self.collection_name,
            )

    @property
    def backend_name(self) -> str:
        return str(self._backend.backend_name)

    def get_backend_summary(self) -> str:
        if self.backend_name == "pgvector":
            host = sanitize_db_url(self.database_url) or "custom"
            return f"Supabase pgvector ({host}, table={self.table_name})"
        return f"ChromaDB ({self.persist_dir})"

    def count(self) -> int:
        return self._backend.count()

    def has_document_chunks(self, document_id: int) -> bool:
        return self._backend.has_document_chunks(document_id)

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        return self._backend.add_chunks(chunks, embeddings)

    def delete_document(self, document_id: int) -> None:
        self._backend.delete_document(document_id)

    def update_document_project(self, document_id: int, project_id: Optional[int]) -> None:
        self._backend.update_document_project(document_id, project_id)

    def get_chunks(
        self,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        return self._backend.get_chunks(document_ids=document_ids, project_id=project_id)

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
        return self._backend.query(
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids,
            project_id=project_id,
        )
