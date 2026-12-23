"""SQLite database manager for ScholarSync AI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from config import get_config


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DatabaseManager:
    """Thread-safe SQLite helper with schema initialization and CRUD operations."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        cfg = get_config()
        self.db_path = Path(db_path) if db_path else cfg.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connection() as conn:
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
                    extracted_text_path TEXT NOT NULL DEFAULT ''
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
            # Ensure a default project exists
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
            conn.execute(
                "INSERT INTO activity_logs (action, details, created_at) VALUES (?, ?, ?)",
                (action, details, _utc_now()),
            )

    def get_recent_activities(self, limit: int = 10) -> list[dict[str, Any]]:
        with self.connection() as conn:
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
            cur = conn.execute(
                "INSERT INTO research_projects (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (name.strip(), description.strip(), now, now),
            )
            project_id = int(cur.lastrowid)
        self.log_activity("Project Created", f"Created project '{name.strip()}'")
        return project_id

    def list_projects(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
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
            row = conn.execute(
                "SELECT * FROM research_projects WHERE id = ?", (project_id,)
            ).fetchone()
            return dict(row) if row else None

    def delete_project(self, project_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM research_projects WHERE id = ?", (project_id,))
        self.log_activity("Project Deleted", f"Deleted project ID {project_id}")

    # ------------------------------------------------------------------
    # Documents & Metadata
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT d.*, m.title, m.authors, m.publication_year, m.abstract, m.extracted_text_path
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
            cur = conn.execute(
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
            doc_id = int(cur.lastrowid)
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
    ) -> None:
        now = _utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = ?, page_count = ?, ocr_pages_count = ?, chunk_count = ?,
                    error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, page_count, ocr_pages_count, chunk_count, error_message, now, document_id),
            )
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
            SELECT d.*, m.title, m.authors, m.publication_year, m.abstract, m.extracted_text_path,
                   p.name AS project_name
            FROM documents d
            LEFT JOIN document_metadata m ON m.document_id = d.id
            LEFT JOIN research_projects p ON p.id = d.project_id
            WHERE 1=1
        """
        params: list[Any] = []
        if project_id is not None:
            query += " AND d.project_id = ?"
            params.append(project_id)
        if status:
            query += " AND d.status = ?"
            params.append(status)
        if search_query.strip():
            like = f"%{search_query.strip()}%"
            query += " AND (d.original_filename LIKE ? OR m.title LIKE ? OR m.authors LIKE ?)"
            params.extend([like, like, like])
        query += " ORDER BY d.id DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_document(self, document_id: int) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT d.*, m.title, m.authors, m.publication_year, m.abstract, m.extracted_text_path,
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
            cur = conn.execute(
                """
                INSERT INTO chat_sessions (project_id, title, selected_doc_ids, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (project_id, title.strip() or "New Research Session", doc_ids_json, now, now),
            )
            return int(cur.lastrowid)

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
        if project_id is not None:
            query += " AND s.project_id = ?"
            params.append(project_id)
        if search_query.strip():
            like = f"%{search_query.strip()}%"
            query += """
                AND (s.title LIKE ? OR EXISTS (
                    SELECT 1 FROM chat_messages m WHERE m.session_id = s.id AND m.content LIKE ?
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
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["selected_doc_ids"] = json.loads(d.get("selected_doc_ids") or "[]")
            return d

    def delete_chat_session(self, session_id: int) -> None:
        with self.connection() as conn:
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
            cur = conn.execute(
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
            msg_id = int(cur.lastrowid)
        if role == "user":
            self.log_activity("Question Asked", content[:120])
        return msg_id

    def get_chat_messages(self, session_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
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
            cur = conn.execute(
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
            bm_id = int(cur.lastrowid)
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
        if project_id is not None:
            query += " AND b.project_id = ?"
            params.append(project_id)
        if search_query.strip():
            like = f"%{search_query.strip()}%"
            query += " AND (b.question LIKE ? OR b.answer LIKE ? OR b.note LIKE ?)"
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
            cur = conn.execute(
                """
                INSERT INTO saved_passages (
                    project_id, document_id, document_name, page_number, passage_text, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, document_id, document_name, page_number, passage_text, note, _utc_now()),
            )
            p_id = int(cur.lastrowid)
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
        if project_id is not None:
            query += " AND sp.project_id = ?"
            params.append(project_id)
        if search_query.strip():
            like = f"%{search_query.strip()}%"
            query += " AND (sp.document_name LIKE ? OR sp.passage_text LIKE ? OR sp.note LIKE ?)"
            params.extend([like, like, like])
        query += " ORDER BY sp.id DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def delete_saved_passage(self, passage_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM saved_passages WHERE id = ?", (passage_id,))

    # ------------------------------------------------------------------
    # Evaluation Datasets & Runs
    # ------------------------------------------------------------------
    def create_evaluation_dataset(
        self, name: str, items: list[dict[str, Any]], project_id: Optional[int] = None
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO evaluation_datasets (name, project_id, items_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name.strip(), project_id, json.dumps(items), now, now),
            )
            return int(cur.lastrowid)

    def update_evaluation_dataset(self, dataset_id: int, items: list[dict[str, Any]]) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE evaluation_datasets SET items_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(items), _utc_now(), dataset_id),
            )

    def list_evaluation_datasets(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM evaluation_datasets ORDER BY id DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["items"] = json.loads(d.pop("items_json") or "[]")
                out.append(d)
            return out

    def get_evaluation_dataset(self, dataset_id: int) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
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
            cur = conn.execute(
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
            run_id = int(cur.lastrowid)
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
            row = conn.execute("SELECT value FROM user_settings WHERE key = ?", (key,)).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["value"])
            except json.JSONDecodeError:
                return row["value"]

    def get_dashboard_stats(self) -> dict[str, int]:
        with self.connection() as conn:
            total_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            indexed_docs = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status = 'indexed'"
            ).fetchone()[0]
            total_projects = conn.execute("SELECT COUNT(*) FROM research_projects").fetchone()[0]
            total_questions = conn.execute(
                "SELECT COUNT(*) FROM chat_messages WHERE role = 'user'"
            ).fetchone()[0]
            total_bookmarks = conn.execute("SELECT COUNT(*) FROM bookmarks").fetchone()[0]
            total_passages = conn.execute("SELECT COUNT(*) FROM saved_passages").fetchone()[0]
            return {
                "total_documents": int(total_docs),
                "indexed_documents": int(indexed_docs),
                "total_projects": int(total_projects),
                "total_questions": int(total_questions),
                "total_bookmarks": int(total_bookmarks),
                "total_passages": int(total_passages),
            }
