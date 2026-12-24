"""Database manager supporting local SQLite and remote PostgreSQL (Supabase) with multi-user isolation."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from config import get_config
from database.backend import (
    UnifiedConnection,
    is_postgres_url,
    open_db_connection,
    sanitize_db_url,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DatabaseManager:
    """Thread-safe database helper supporting remote PostgreSQL (Supabase) and local SQLite fallback."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        database_url: Optional[str] = None,
        user_id: int = 1,
        connection_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        cfg = get_config()
        resolved_url = cfg.database_url if (database_url is None and db_path is None) else (database_url or "")
        self.database_url = resolved_url.strip()
        self.connection_factory = connection_factory
        self.backend = "postgres" if (connection_factory is not None or is_postgres_url(self.database_url)) else "sqlite"
        self.user_id = max(1, int(user_id))
        self.db_path = Path(db_path) if db_path else cfg.db_path
        if self.backend == "sqlite":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._like_op = "ILIKE" if self.backend == "postgres" else "LIKE"
        self._init_schema()

    def get_backend_summary(self) -> str:
        if self.backend == "postgres":
            return f"PostgreSQL ({sanitize_db_url(self.database_url) or 'custom'})"
        return f"SQLite ({self.db_path})"

    @contextmanager
    def connection(self) -> Iterator[UnifiedConnection]:
        with open_db_connection(
            backend=self.backend,
            db_path=self.db_path,
            database_url=self.database_url,
            foreign_keys=True,
            connection_factory=self.connection_factory,
        ) as conn:
            yield conn

    def _init_schema(self) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS research_projects (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL DEFAULT 1,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE (user_id, name)
                    );

                    CREATE TABLE IF NOT EXISTS documents (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL DEFAULT 1,
                        project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                        original_filename TEXT NOT NULL,
                        stored_filename TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        file_hash TEXT NOT NULL,
                        file_size_bytes BIGINT NOT NULL,
                        page_count INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'pending',
                        error_message TEXT NOT NULL DEFAULT '',
                        ocr_pages_count INTEGER NOT NULL DEFAULT 0,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE (user_id, file_hash)
                    );

                    CREATE TABLE IF NOT EXISTS document_metadata (
                        document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                        title TEXT NOT NULL DEFAULT '',
                        authors TEXT NOT NULL DEFAULT '',
                        publication_year TEXT NOT NULL DEFAULT '',
                        abstract TEXT NOT NULL DEFAULT '',
                        extracted_text_path TEXT NOT NULL DEFAULT '',
                        pages_json TEXT NOT NULL DEFAULT ''
                    );

                    CREATE TABLE IF NOT EXISTS chat_sessions (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL DEFAULT 1,
                        project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                        title TEXT NOT NULL,
                        selected_doc_ids TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id SERIAL PRIMARY KEY,
                        session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        citations_json TEXT NOT NULL DEFAULT '[]',
                        verification_json TEXT NOT NULL DEFAULT '{}',
                        retrieved_chunks_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS bookmarks (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL DEFAULT 1,
                        project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                        session_id INTEGER REFERENCES chat_sessions(id) ON DELETE SET NULL,
                        message_id INTEGER REFERENCES chat_messages(id) ON DELETE SET NULL,
                        question TEXT NOT NULL DEFAULT '',
                        answer TEXT NOT NULL,
                        citations_json TEXT NOT NULL DEFAULT '[]',
                        note TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS saved_passages (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL DEFAULT 1,
                        project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                        document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                        document_name TEXT NOT NULL,
                        page_number INTEGER NOT NULL,
                        passage_text TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS evaluation_datasets (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL DEFAULT 1,
                        name TEXT NOT NULL,
                        project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                        items_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS evaluation_runs (
                        id SERIAL PRIMARY KEY,
                        dataset_id INTEGER NOT NULL REFERENCES evaluation_datasets(id) ON DELETE CASCADE,
                        top_k INTEGER NOT NULL,
                        precision_at_k DOUBLE PRECISION NOT NULL,
                        recall_at_k DOUBLE PRECISION NOT NULL,
                        avg_retrieval_ms DOUBLE PRECISION NOT NULL,
                        faithfulness_score DOUBLE PRECISION,
                        citation_accuracy DOUBLE PRECISION,
                        answer_relevance DOUBLE PRECISION,
                        details_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS user_settings (
                        user_id INTEGER NOT NULL DEFAULT 1,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (user_id, key)
                    );

                    CREATE TABLE IF NOT EXISTS activity_logs (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL DEFAULT 1,
                        action TEXT NOT NULL,
                        details TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_documents_user_project ON documents(user_id, project_id);
                    CREATE INDEX IF NOT EXISTS idx_documents_user_hash ON documents(user_id, file_hash);
                    CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id);
                    CREATE INDEX IF NOT EXISTS idx_bookmarks_user_project ON bookmarks(user_id, project_id);
                    CREATE INDEX IF NOT EXISTS idx_saved_passages_doc ON saved_passages(document_id);
                    CREATE INDEX IF NOT EXISTS idx_eval_runs_dataset ON evaluation_runs(dataset_id);
                    CREATE INDEX IF NOT EXISTS idx_activity_user ON activity_logs(user_id);
                    """
                )
                existing = conn.execute(
                    "SELECT id FROM research_projects WHERE user_id = ? AND name = ?",
                    (self.user_id, "General Research"),
                ).fetchone()
                if not existing:
                    now = _utc_now()
                    conn.execute(
                        """
                        INSERT INTO research_projects (user_id, name, description, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (self.user_id, "General Research", "Default workspace for uploaded research papers.", now, now),
                    )
                return

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    error_message TEXT NOT NULL DEFAULT '',
                    ocr_pages_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS document_metadata (
                    document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                    title TEXT NOT NULL DEFAULT '',
                    authors TEXT NOT NULL DEFAULT '',
                    publication_year TEXT NOT NULL DEFAULT '',
                    abstract TEXT NOT NULL DEFAULT '',
                    extracted_text_path TEXT NOT NULL DEFAULT '',
                    pages_json TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                    title TEXT NOT NULL,
                    selected_doc_ids TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    verification_json TEXT NOT NULL DEFAULT '{}',
                    retrieved_chunks_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bookmarks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                    session_id INTEGER REFERENCES chat_sessions(id) ON DELETE SET NULL,
                    message_id INTEGER REFERENCES chat_messages(id) ON DELETE SET NULL,
                    question TEXT NOT NULL DEFAULT '',
                    answer TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS saved_passages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                    document_name TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    passage_text TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_datasets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    project_id INTEGER REFERENCES research_projects(id) ON DELETE SET NULL,
                    items_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL REFERENCES evaluation_datasets(id) ON DELETE CASCADE,
                    top_k INTEGER NOT NULL,
                    precision_at_k REAL NOT NULL,
                    recall_at_k REAL NOT NULL,
                    avg_retrieval_ms REAL NOT NULL,
                    faithfulness_score REAL,
                    citation_accuracy REAL,
                    answer_relevance REAL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_project ON documents(project_id);
                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
                CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id);
                CREATE INDEX IF NOT EXISTS idx_bookmarks_project ON bookmarks(project_id);
                CREATE INDEX IF NOT EXISTS idx_saved_passages_doc ON saved_passages(document_id);
                CREATE INDEX IF NOT EXISTS idx_eval_runs_dataset ON evaluation_runs(dataset_id);
                """
            )
            # Lightweight SQLite migration for pre-existing local databases lacking pages_json
            cols = conn.execute("PRAGMA table_info(document_metadata)").fetchall()
            col_names = {c["name"] for c in cols}
            if "pages_json" not in col_names:
                conn.execute("ALTER TABLE document_metadata ADD COLUMN pages_json TEXT NOT NULL DEFAULT ''")

            existing = conn.execute(
                "SELECT id FROM research_projects WHERE name = ?", ("General Research",)
            ).fetchone()
            if not existing:
                now = _utc_now()
                conn.execute(
                    "INSERT INTO research_projects (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    ("General Research", "Default workspace for uploaded research papers.", now, now),
                )

    # ------------------------------------------------------------------
    # Activity Logs
    # ------------------------------------------------------------------
    def log_activity(self, action: str, details: str = "") -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "INSERT INTO activity_logs (user_id, action, details, created_at) VALUES (?, ?, ?, ?)",
                    (self.user_id, action, details, _utc_now()),
                )
            else:
                conn.execute(
                    "INSERT INTO activity_logs (action, details, created_at) VALUES (?, ?, ?)",
                    (action, details, _utc_now()),
                )

    def get_recent_activities(self, limit: int = 10) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                rows = conn.execute(
                    "SELECT * FROM activity_logs WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                    (self.user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM activity_logs ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Research Projects
    # ------------------------------------------------------------------
    def create_project(self, name: str, description: str = "") -> int:
        now = _utc_now()
        with self.connection() as conn:
            if self.backend == "postgres":
                project_id = conn.insert(
                    """
                    INSERT INTO research_projects (user_id, name, description, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (self.user_id, name.strip(), description.strip(), now, now),
                )
            else:
                project_id = conn.insert(
                    "INSERT INTO research_projects (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (name.strip(), description.strip(), now, now),
                )
        self.log_activity("Project Created", f"Created project '{name.strip()}'")
        return project_id

    def list_projects(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                rows = conn.execute(
                    """
                    SELECT p.*, COUNT(d.id) AS document_count
                    FROM research_projects p
                    LEFT JOIN documents d ON d.project_id = p.id AND d.user_id = p.user_id
                    WHERE p.user_id = ?
                    GROUP BY p.id
                    ORDER BY p.id ASC
                    """,
                    (self.user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT p.*, COUNT(d.id) AS document_count
                    FROM research_projects p
                    LEFT JOIN documents d ON d.project_id = p.id
                    GROUP BY p.id
                    ORDER BY p.id ASC
                    """
                ).fetchall()
            return [dict(r) for r in rows]

    def get_project(self, project_id: int) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                row = conn.execute(
                    "SELECT * FROM research_projects WHERE id = ? AND user_id = ?",
                    (project_id, self.user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM research_projects WHERE id = ?", (project_id,)
                ).fetchone()
            return dict(row) if row else None

    def delete_project(self, project_id: int) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "DELETE FROM research_projects WHERE id = ? AND user_id = ?",
                    (project_id, self.user_id),
                )
            else:
                conn.execute("DELETE FROM research_projects WHERE id = ?", (project_id,))
        self.log_activity("Project Deleted", f"Deleted project ID {project_id}")

    # ------------------------------------------------------------------
    # Documents & Metadata
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                row = conn.execute(
                    """
                    SELECT d.*, m.title, m.authors, m.publication_year, m.abstract, m.extracted_text_path, m.pages_json
                    FROM documents d
                    LEFT JOIN document_metadata m ON m.document_id = d.id
                    WHERE d.file_hash = ? AND d.user_id = ?
                    """,
                    (file_hash, self.user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT d.*, m.title, m.authors, m.publication_year, m.abstract, m.extracted_text_path, m.pages_json
                    FROM documents d
                    LEFT JOIN document_metadata m ON m.document_id = d.id
                    WHERE d.file_hash = ?
                    """,
                    (file_hash,),
                ).fetchone()
            return dict(row) if row else None

    def create_document(
        self,
        project_id: Optional[int],
        original_filename: str,
        stored_filename: str,
        file_path: str,
        file_hash: str,
        file_size_bytes: int,
        status: str = "pending",
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            if self.backend == "postgres":
                doc_id = conn.insert(
                    """
                    INSERT INTO documents (
                        user_id, project_id, original_filename, stored_filename, file_path,
                        file_hash, file_size_bytes, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.user_id,
                        project_id,
                        original_filename,
                        stored_filename,
                        file_path,
                        file_hash,
                        file_size_bytes,
                        status,
                        now,
                        now,
                    ),
                )
            else:
                doc_id = conn.insert(
                    """
                    INSERT INTO documents (
                        project_id, original_filename, stored_filename, file_path,
                        file_hash, file_size_bytes, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        original_filename,
                        stored_filename,
                        file_path,
                        file_hash,
                        file_size_bytes,
                        status,
                        now,
                        now,
                    ),
                )
            conn.execute(
                "INSERT INTO document_metadata (document_id) VALUES (?)",
                (doc_id,),
            )
        self.log_activity("Document Uploaded", f"Uploaded '{original_filename}'")
        return doc_id

    def update_document_processing(
        self,
        document_id: int,
        status: str,
        page_count: int = 0,
        ocr_pages_count: int = 0,
        chunk_count: int = 0,
        error_message: str = "",
        title: str = "",
        authors: str = "",
        publication_year: str = "",
        abstract: str = "",
        extracted_text_path: str = "",
        pages_json: Optional[str] = None,
    ) -> None:
        now = _utc_now()
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    """
                    UPDATE documents
                    SET status = ?, page_count = ?, ocr_pages_count = ?, chunk_count = ?,
                        error_message = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (status, page_count, ocr_pages_count, chunk_count, error_message, now, document_id, self.user_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE documents
                    SET status = ?, page_count = ?, ocr_pages_count = ?, chunk_count = ?,
                        error_message = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (status, page_count, ocr_pages_count, chunk_count, error_message, now, document_id),
                )
            if pages_json is not None:
                conn.execute(
                    """
                    UPDATE document_metadata
                    SET title = ?, authors = ?, publication_year = ?, abstract = ?,
                        extracted_text_path = ?, pages_json = ?
                    WHERE document_id = ?
                    """,
                    (title, authors, publication_year, abstract, extracted_text_path, pages_json, document_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE document_metadata
                    SET title = ?, authors = ?, publication_year = ?, abstract = ?, extracted_text_path = ?
                    WHERE document_id = ?
                    """,
                    (title, authors, publication_year, abstract, extracted_text_path, document_id),
                )

    def update_document_project(self, document_id: int, project_id: Optional[int]) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "UPDATE documents SET project_id = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                    (project_id, _utc_now(), document_id, self.user_id),
                )
            else:
                conn.execute(
                    "UPDATE documents SET project_id = ?, updated_at = ? WHERE id = ?",
                    (project_id, _utc_now(), document_id),
                )

    def list_documents(
        self,
        project_id: Optional[int] = None,
        status: Optional[str] = None,
        search_query: str = "",
    ) -> list[dict[str, Any]]:
        query = """
            SELECT d.*, m.title, m.authors, m.publication_year, m.abstract, m.extracted_text_path, m.pages_json,
                   p.name AS project_name
            FROM documents d
            LEFT JOIN document_metadata m ON m.document_id = d.id
            LEFT JOIN research_projects p ON p.id = d.project_id
            WHERE 1=1
        """
        params: list[Any] = []
        if self.backend == "postgres":
            query += " AND d.user_id = ?"
            params.append(self.user_id)
        if project_id is not None:
            query += " AND d.project_id = ?"
            params.append(project_id)
        if status:
            query += " AND d.status = ?"
            params.append(status)
        if search_query.strip():
            like = f"%{search_query.strip()}%"
            op = self._like_op
            query += f" AND (d.original_filename {op} ? OR m.title {op} ? OR m.authors {op} ?)"
            params.extend([like, like, like])
        query += " ORDER BY d.id DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_document(self, document_id: int) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                row = conn.execute(
                    """
                    SELECT d.*, m.title, m.authors, m.publication_year, m.abstract, m.extracted_text_path, m.pages_json,
                           p.name AS project_name
                    FROM documents d
                    LEFT JOIN document_metadata m ON m.document_id = d.id
                    LEFT JOIN research_projects p ON p.id = d.project_id
                    WHERE d.id = ? AND d.user_id = ?
                    """,
                    (document_id, self.user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT d.*, m.title, m.authors, m.publication_year, m.abstract, m.extracted_text_path, m.pages_json,
                           p.name AS project_name
                    FROM documents d
                    LEFT JOIN document_metadata m ON m.document_id = d.id
                    LEFT JOIN research_projects p ON p.id = d.project_id
                    WHERE d.id = ?
                    """,
                    (document_id,),
                ).fetchone()
            return dict(row) if row else None

    def delete_document(self, document_id: int) -> None:
        doc = self.get_document(document_id)
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "DELETE FROM documents WHERE id = ? AND user_id = ?",
                    (document_id, self.user_id),
                )
            else:
                conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        if doc:
            self.log_activity("Document Deleted", f"Deleted '{doc['original_filename']}'")

    # ------------------------------------------------------------------
    # Chat Sessions & Messages
    # ------------------------------------------------------------------
    def create_chat_session(
        self, title: str, project_id: Optional[int] = None, selected_doc_ids: Optional[list[int]] = None
    ) -> int:
        now = _utc_now()
        doc_ids_json = json.dumps(selected_doc_ids or [])
        with self.connection() as conn:
            if self.backend == "postgres":
                return conn.insert(
                    """
                    INSERT INTO chat_sessions (user_id, project_id, title, selected_doc_ids, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (self.user_id, project_id, title.strip() or "New Research Session", doc_ids_json, now, now),
                )
            return conn.insert(
                """
                INSERT INTO chat_sessions (project_id, title, selected_doc_ids, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (project_id, title.strip() or "New Research Session", doc_ids_json, now, now),
            )

    def update_chat_session(
        self,
        session_id: int,
        title: Optional[str] = None,
        selected_doc_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        params: list[Any] = [_utc_now()]
        if title is not None:
            fields.append("title = ?")
            params.append(title.strip())
        if selected_doc_ids is not None:
            fields.append("selected_doc_ids = ?")
            params.append(json.dumps(selected_doc_ids))
        if project_id is not None:
            fields.append("project_id = ?")
            params.append(project_id)
        params.append(session_id)
        with self.connection() as conn:
            if self.backend == "postgres":
                params.append(self.user_id)
                conn.execute(
                    f"UPDATE chat_sessions SET {', '.join(fields)} WHERE id = ? AND user_id = ?",
                    params,
                )
            else:
                conn.execute(f"UPDATE chat_sessions SET {', '.join(fields)} WHERE id = ?", params)

    def list_chat_sessions(
        self, project_id: Optional[int] = None, search_query: str = ""
    ) -> list[dict[str, Any]]:
        query = """
            SELECT s.*, p.name AS project_name,
                   (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
            FROM chat_sessions s
            LEFT JOIN research_projects p ON p.id = s.project_id
            WHERE 1=1
        """
        params: list[Any] = []
        if self.backend == "postgres":
            query += " AND s.user_id = ?"
            params.append(self.user_id)
        if project_id is not None:
            query += " AND s.project_id = ?"
            params.append(project_id)
        if search_query.strip():
            like = f"%{search_query.strip()}%"
            op = self._like_op
            query += f"""
                AND (s.title {op} ? OR EXISTS (
                    SELECT 1 FROM chat_messages m WHERE m.session_id = s.id AND m.content {op} ?
                ))
            """
            params.extend([like, like])
        query += " ORDER BY s.updated_at DESC, s.id DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                d["selected_doc_ids"] = json.loads(d.get("selected_doc_ids") or "[]")
                results.append(d)
            return results

    def get_chat_session(self, session_id: int) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                row = conn.execute(
                    "SELECT * FROM chat_sessions WHERE id = ? AND user_id = ?",
                    (session_id, self.user_id),
                ).fetchone()
            else:
                row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["selected_doc_ids"] = json.loads(d.get("selected_doc_ids") or "[]")
            return d

    def delete_chat_session(self, session_id: int) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "DELETE FROM chat_sessions WHERE id = ? AND user_id = ?",
                    (session_id, self.user_id),
                )
            else:
                conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))

    def add_chat_message(
        self,
        session_id: int,
        role: str,
        content: str,
        citations: Optional[list[dict[str, Any]]] = None,
        verification: Optional[dict[str, Any]] = None,
        retrieved_chunks: Optional[list[dict[str, Any]]] = None,
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            msg_id = conn.insert(
                """
                INSERT INTO chat_messages (
                    session_id, role, content, citations_json, verification_json,
                    retrieved_chunks_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    json.dumps(verification or {}),
                    json.dumps(retrieved_chunks or []),
                    now,
                ),
            )
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        if role == "user":
            self.log_activity("Question Asked", content[:120])
        return msg_id

    def get_chat_messages(self, session_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                rows = conn.execute(
                    """
                    SELECT m.*
                    FROM chat_messages m
                    JOIN chat_sessions s ON s.id = m.session_id
                    WHERE m.session_id = ? AND s.user_id = ?
                    ORDER BY m.id ASC
                    """,
                    (session_id, self.user_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            messages = []
            for r in rows:
                d = dict(r)
                d["citations"] = json.loads(d.pop("citations_json") or "[]")
                d["verification"] = json.loads(d.pop("verification_json") or "{}")
                d["retrieved_chunks"] = json.loads(d.pop("retrieved_chunks_json") or "[]")
                messages.append(d)
            return messages

    def clear_chat_messages(self, session_id: int) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                sess = conn.execute(
                    "SELECT id FROM chat_sessions WHERE id = ? AND user_id = ?",
                    (session_id, self.user_id),
                ).fetchone()
                if not sess:
                    return
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (_utc_now(), session_id))

    # ------------------------------------------------------------------
    # Bookmarks & Saved Passages
    # ------------------------------------------------------------------
    def add_bookmark(
        self,
        answer: str,
        question: str = "",
        citations: Optional[list[dict[str, Any]]] = None,
        note: str = "",
        project_id: Optional[int] = None,
        session_id: Optional[int] = None,
        message_id: Optional[int] = None,
    ) -> int:
        with self.connection() as conn:
            if self.backend == "postgres":
                bm_id = conn.insert(
                    """
                    INSERT INTO bookmarks (
                        user_id, project_id, session_id, message_id, question, answer, citations_json, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.user_id,
                        project_id,
                        session_id,
                        message_id,
                        question,
                        answer,
                        json.dumps(citations or []),
                        note,
                        _utc_now(),
                    ),
                )
            else:
                bm_id = conn.insert(
                    """
                    INSERT INTO bookmarks (
                        project_id, session_id, message_id, question, answer, citations_json, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        session_id,
                        message_id,
                        question,
                        answer,
                        json.dumps(citations or []),
                        note,
                        _utc_now(),
                    ),
                )
        self.log_activity("Answer Bookmarked", question[:100] or "Saved research answer")
        return bm_id

    def list_bookmarks(self, project_id: Optional[int] = None, search_query: str = "") -> list[dict[str, Any]]:
        query = """
            SELECT b.*, p.name AS project_name
            FROM bookmarks b
            LEFT JOIN research_projects p ON p.id = b.project_id
            WHERE 1=1
        """
        params: list[Any] = []
        if self.backend == "postgres":
            query += " AND b.user_id = ?"
            params.append(self.user_id)
        if project_id is not None:
            query += " AND b.project_id = ?"
            params.append(project_id)
        if search_query.strip():
            like = f"%{search_query.strip()}%"
            op = self._like_op
            query += f" AND (b.question {op} ? OR b.answer {op} ? OR b.note {op} ?)"
            params.extend([like, like, like])
        query += " ORDER BY b.id DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["citations"] = json.loads(d.pop("citations_json") or "[]")
                out.append(d)
            return out

    def delete_bookmark(self, bookmark_id: int) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "DELETE FROM bookmarks WHERE id = ? AND user_id = ?",
                    (bookmark_id, self.user_id),
                )
            else:
                conn.execute("DELETE FROM bookmarks WHERE id = ?", (bookmark_id,))

    def add_saved_passage(
        self,
        document_id: Optional[int],
        document_name: str,
        page_number: int,
        passage_text: str,
        note: str = "",
        project_id: Optional[int] = None,
    ) -> int:
        with self.connection() as conn:
            if self.backend == "postgres":
                p_id = conn.insert(
                    """
                    INSERT INTO saved_passages (
                        user_id, project_id, document_id, document_name, page_number, passage_text, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (self.user_id, project_id, document_id, document_name, page_number, passage_text, note, _utc_now()),
                )
            else:
                p_id = conn.insert(
                    """
                    INSERT INTO saved_passages (
                        project_id, document_id, document_name, page_number, passage_text, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (project_id, document_id, document_name, page_number, passage_text, note, _utc_now()),
                )
        self.log_activity("Passage Saved", f"{document_name} (p. {page_number})")
        return p_id

    def list_saved_passages(
        self, project_id: Optional[int] = None, search_query: str = ""
    ) -> list[dict[str, Any]]:
        query = """
            SELECT sp.*, p.name AS project_name
            FROM saved_passages sp
            LEFT JOIN research_projects p ON p.id = sp.project_id
            WHERE 1=1
        """
        params: list[Any] = []
        if self.backend == "postgres":
            query += " AND sp.user_id = ?"
            params.append(self.user_id)
        if project_id is not None:
            query += " AND sp.project_id = ?"
            params.append(project_id)
        if search_query.strip():
            like = f"%{search_query.strip()}%"
            op = self._like_op
            query += f" AND (sp.document_name {op} ? OR sp.passage_text {op} ? OR sp.note {op} ?)"
            params.extend([like, like, like])
        query += " ORDER BY sp.id DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def delete_saved_passage(self, passage_id: int) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "DELETE FROM saved_passages WHERE id = ? AND user_id = ?",
                    (passage_id, self.user_id),
                )
            else:
                conn.execute("DELETE FROM saved_passages WHERE id = ?", (passage_id,))

    # ------------------------------------------------------------------
    # Evaluation Datasets & Runs
    # ------------------------------------------------------------------
    def create_evaluation_dataset(
        self, name: str, items: list[dict[str, Any]], project_id: Optional[int] = None
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            if self.backend == "postgres":
                return conn.insert(
                    """
                    INSERT INTO evaluation_datasets (user_id, name, project_id, items_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (self.user_id, name.strip(), project_id, json.dumps(items), now, now),
                )
            return conn.insert(
                """
                INSERT INTO evaluation_datasets (name, project_id, items_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name.strip(), project_id, json.dumps(items), now, now),
            )

    def update_evaluation_dataset(self, dataset_id: int, items: list[dict[str, Any]]) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "UPDATE evaluation_datasets SET items_json = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                    (json.dumps(items), _utc_now(), dataset_id, self.user_id),
                )
            else:
                conn.execute(
                    "UPDATE evaluation_datasets SET items_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(items), _utc_now(), dataset_id),
                )

    def list_evaluation_datasets(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                rows = conn.execute(
                    "SELECT * FROM evaluation_datasets WHERE user_id = ? ORDER BY id DESC",
                    (self.user_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM evaluation_datasets ORDER BY id DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["items"] = json.loads(d.pop("items_json") or "[]")
                out.append(d)
            return out

    def get_evaluation_dataset(self, dataset_id: int) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            if self.backend == "postgres":
                row = conn.execute(
                    "SELECT * FROM evaluation_datasets WHERE id = ? AND user_id = ?",
                    (dataset_id, self.user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM evaluation_datasets WHERE id = ?", (dataset_id,)
                ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["items"] = json.loads(d.pop("items_json") or "[]")
            return d

    def delete_evaluation_dataset(self, dataset_id: int) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    "DELETE FROM evaluation_datasets WHERE id = ? AND user_id = ?",
                    (dataset_id, self.user_id),
                )
            else:
                conn.execute("DELETE FROM evaluation_datasets WHERE id = ?", (dataset_id,))

    def save_evaluation_run(
        self,
        dataset_id: int,
        top_k: int,
        precision_at_k: float,
        recall_at_k: float,
        avg_retrieval_ms: float,
        faithfulness_score: Optional[float],
        citation_accuracy: Optional[float],
        answer_relevance: Optional[float],
        details: dict[str, Any],
    ) -> int:
        with self.connection() as conn:
            run_id = conn.insert(
                """
                INSERT INTO evaluation_runs (
                    dataset_id, top_k, precision_at_k, recall_at_k, avg_retrieval_ms,
                    faithfulness_score, citation_accuracy, answer_relevance, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    top_k,
                    precision_at_k,
                    recall_at_k,
                    avg_retrieval_ms,
                    faithfulness_score,
                    citation_accuracy,
                    answer_relevance,
                    json.dumps(details),
                    _utc_now(),
                ),
            )
        self.log_activity("RAG Evaluation Run", f"Dataset {dataset_id} @ Top-{top_k}")
        return run_id

    def list_evaluation_runs(self, dataset_id: Optional[int] = None) -> list[dict[str, Any]]:
        query = """
            SELECT r.*, d.name AS dataset_name
            FROM evaluation_runs r
            JOIN evaluation_datasets d ON d.id = r.dataset_id
            WHERE 1=1
        """
        params: list[Any] = []
        if self.backend == "postgres":
            query += " AND d.user_id = ?"
            params.append(self.user_id)
        if dataset_id is not None:
            query += " AND r.dataset_id = ?"
            params.append(dataset_id)
        query += " ORDER BY r.id DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json") or "{}")
                out.append(d)
            return out

    # ------------------------------------------------------------------
    # User Settings & Dashboard Stats
    # ------------------------------------------------------------------
    def set_setting(self, key: str, value: Any) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.execute(
                    """
                    INSERT INTO user_settings (user_id, key, value, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id, key) DO UPDATE
                    SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (self.user_id, key, json.dumps(value), _utc_now()),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO user_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (key, json.dumps(value), _utc_now()),
                )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connection() as conn:
            if self.backend == "postgres":
                row = conn.execute(
                    "SELECT value FROM user_settings WHERE user_id = ? AND key = ?",
                    (self.user_id, key),
                ).fetchone()
            else:
                row = conn.execute("SELECT value FROM user_settings WHERE key = ?", (key,)).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["value"])
            except json.JSONDecodeError:
                return row["value"]

    def get_dashboard_stats(self) -> dict[str, int]:
        with self.connection() as conn:
            if self.backend == "postgres":
                total_docs = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM documents WHERE user_id = ?", (self.user_id,)
                ).fetchone()["cnt"]
                indexed_docs = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM documents WHERE user_id = ? AND status = 'indexed'",
                    (self.user_id,),
                ).fetchone()["cnt"]
                total_projects = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM research_projects WHERE user_id = ?", (self.user_id,)
                ).fetchone()["cnt"]
                total_questions = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM chat_messages m
                    JOIN chat_sessions s ON s.id = m.session_id
                    WHERE s.user_id = ? AND m.role = 'user'
                    """,
                    (self.user_id,),
                ).fetchone()["cnt"]
                total_bookmarks = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM bookmarks WHERE user_id = ?", (self.user_id,)
                ).fetchone()["cnt"]
                total_passages = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM saved_passages WHERE user_id = ?", (self.user_id,)
                ).fetchone()["cnt"]
            else:
                total_docs = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()["cnt"]
                indexed_docs = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM documents WHERE status = 'indexed'"
                ).fetchone()["cnt"]
                total_projects = conn.execute("SELECT COUNT(*) AS cnt FROM research_projects").fetchone()["cnt"]
                total_questions = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM chat_messages WHERE role = 'user'"
                ).fetchone()["cnt"]
                total_bookmarks = conn.execute("SELECT COUNT(*) AS cnt FROM bookmarks").fetchone()["cnt"]
                total_passages = conn.execute("SELECT COUNT(*) AS cnt FROM saved_passages").fetchone()["cnt"]

            return {
                "total_documents": int(total_docs),
                "indexed_documents": int(indexed_docs),
                "total_projects": int(total_projects),
                "total_questions": int(total_questions),
                "total_bookmarks": int(total_bookmarks),
                "total_passages": int(total_passages),
            }
