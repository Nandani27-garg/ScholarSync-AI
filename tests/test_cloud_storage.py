"""Tests for persistent cloud storage abstraction (PostgreSQL + Supabase pgvector vs local SQLite/ChromaDB)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from auth import AuthManager
from config import AppConfig
from core.pdf_processor import PDFProcessor
from core.vector_store import VectorStore
from database.backend import is_postgres_url, is_unique_violation, sanitize_db_url, to_pg_placeholders
from database.db_manager import DatabaseManager
from database.models import PageText, TextChunk


class _FakePgCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = rows or []

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakePgConnection:
    """In-memory mock mimicking psycopg3 dict_row connections for offline Postgres + pgvector tests."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.users: list[dict[str, Any]] = []
        self.login_attempts: dict[str, dict[str, Any]] = {}
        self.projects: list[dict[str, Any]] = []
        self.documents: list[dict[str, Any]] = []
        self.doc_metadata: dict[int, dict[str, Any]] = {}
        self.settings: dict[tuple[int, str], dict[str, Any]] = {}
        self.chunks: dict[tuple[int, str, str], dict[str, Any]] = {}
        self._next_ids: dict[str, int] = {"users": 1, "projects": 1, "documents": 1}
        self.committed = False
        self.rolled_back = False

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakePgCursor:
        self.executed.append((sql, params))
        norm = " ".join(sql.strip().split())
        low = norm.lower()

        if low.startswith(("create ", "alter ")):
            return _FakePgCursor()

        # --- AuthManager queries ---
        if "from users where email =" in low:
            email = params[0]
            rows = [u for u in self.users if u["email"] == email]
            return _FakePgCursor(rows)
        if "from users where id =" in low:
            uid = int(params[0])
            rows = [u for u in self.users if u["id"] == uid]
            return _FakePgCursor(rows)
        if low.startswith("insert into users"):
            full_name, email, pw_hash, created_at = params
            if any(u["email"] == email for u in self.users):
                err = RuntimeError('duplicate key value violates unique constraint "users_email_key"')
                setattr(err, "sqlstate", "23505")
                raise err
            uid = self._next_ids["users"]
            self._next_ids["users"] += 1
            row = {
                "id": uid,
                "full_name": full_name,
                "email": email,
                "password_hash": pw_hash,
                "created_at": created_at,
            }
            self.users.append(row)
            return _FakePgCursor([{"id": uid}])
        if "from login_attempts where email =" in low:
            row = self.login_attempts.get(params[0])
            return _FakePgCursor([row] if row else [])
        if low.startswith("insert into login_attempts"):
            email, cnt, locked = params
            self.login_attempts[email] = {"email": email, "failed_count": cnt, "locked_until": locked}
            return _FakePgCursor()
        if low.startswith("delete from login_attempts"):
            self.login_attempts.pop(params[0], None)
            return _FakePgCursor()

        # --- DatabaseManager queries ---
        if "select id from research_projects where user_id =" in low:
            uid, name = int(params[0]), params[1]
            rows = [p for p in self.projects if p["user_id"] == uid and p["name"] == name]
            return _FakePgCursor(rows)
        if low.startswith("insert into research_projects"):
            uid, name, desc, ca, ua = params
            pid = self._next_ids["projects"]
            self._next_ids["projects"] += 1
            self.projects.append(
                {"id": pid, "user_id": uid, "name": name, "description": desc, "created_at": ca, "updated_at": ua}
            )
            return _FakePgCursor([{"id": pid}])
        if "from research_projects p" in low:
            uid = int(params[0])
            rows = []
            for p in self.projects:
                if p["user_id"] == uid:
                    cnt = sum(1 for d in self.documents if d["user_id"] == uid and d["project_id"] == p["id"])
                    rows.append({**p, "document_count": cnt})
            return _FakePgCursor(rows)
        if low.startswith("insert into documents"):
            uid, pid, orig, stored, fpath, fhash, fsize, status, ca, ua = params
            did = self._next_ids["documents"]
            self._next_ids["documents"] += 1
            self.documents.append(
                {
                    "id": did,
                    "user_id": uid,
                    "project_id": pid,
                    "original_filename": orig,
                    "stored_filename": stored,
                    "file_path": fpath,
                    "file_hash": fhash,
                    "file_size_bytes": fsize,
                    "page_count": 0,
                    "status": status,
                    "error_message": "",
                    "ocr_pages_count": 0,
                    "chunk_count": 0,
                    "created_at": ca,
                    "updated_at": ua,
                }
            )
            return _FakePgCursor([{"id": did}])
        if low.startswith("insert into document_metadata"):
            did = int(params[0])
            self.doc_metadata[did] = {
                "document_id": did,
                "title": "",
                "authors": "",
                "publication_year": "",
                "abstract": "",
                "extracted_text_path": "",
                "pages_json": "",
            }
            return _FakePgCursor()
        if low.startswith("update documents set status ="):
            status, pc, oc, cc, err_msg, ua, did, uid = params
            for d in self.documents:
                if d["id"] == did and d["user_id"] == uid:
                    d.update(
                        status=status,
                        page_count=pc,
                        ocr_pages_count=oc,
                        chunk_count=cc,
                        error_message=err_msg,
                        updated_at=ua,
                    )
            return _FakePgCursor()
        if low.startswith("update document_metadata set"):
            if "pages_json =" in low:
                title, authors, year, abstract, ep, pj, did = params
                self.doc_metadata[did].update(
                    title=title,
                    authors=authors,
                    publication_year=year,
                    abstract=abstract,
                    extracted_text_path=ep,
                    pages_json=pj,
                )
            else:
                title, authors, year, abstract, ep, did = params
                self.doc_metadata[did].update(
                    title=title,
                    authors=authors,
                    publication_year=year,
                    abstract=abstract,
                    extracted_text_path=ep,
                )
            return _FakePgCursor()
        if "from documents d" in low and "where d.id = %s and d.user_id = %s" in low:
            did, uid = int(params[0]), int(params[1])
            rows = []
            for d in self.documents:
                if d["id"] == did and d["user_id"] == uid:
                    meta = self.doc_metadata.get(did, {})
                    pname = next((p["name"] for p in self.projects if p["id"] == d["project_id"]), None)
                    rows.append({**d, **meta, "project_name": pname})
            return _FakePgCursor(rows)
        if "select count(*) as cnt from document_chunks" in low:
            uid, col = int(params[0]), params[1]
            cnt = sum(1 for (u, c, _) in self.chunks if u == uid and c == col)
            return _FakePgCursor([{"cnt": cnt}])
        if "select count(*) as cnt from documents where user_id = %s and status = 'indexed'" in low:
            uid = int(params[0])
            return _FakePgCursor(
                [{"cnt": sum(1 for d in self.documents if d["user_id"] == uid and d["status"] == "indexed")}]
            )
        if "select count(*) as cnt from documents where user_id = %s" in low:
            uid = int(params[0])
            return _FakePgCursor([{"cnt": sum(1 for d in self.documents if d["user_id"] == uid)}])
        if "select count(*) as cnt from research_projects where user_id = %s" in low:
            uid = int(params[0])
            return _FakePgCursor([{"cnt": sum(1 for p in self.projects if p["user_id"] == uid)}])
        if "select count(*) as cnt from" in low:
            return _FakePgCursor([{"cnt": 0}])
        if low.startswith("insert into user_settings"):
            uid, k, v, ua = params
            self.settings[(int(uid), k)] = {"user_id": int(uid), "key": k, "value": v, "updated_at": ua}
            return _FakePgCursor()
        if "from user_settings where user_id = %s and key = %s" in low:
            row = self.settings.get((int(params[0]), params[1]))
            return _FakePgCursor([row] if row else [])
        if low.startswith("insert into activity_logs"):
            return _FakePgCursor()

        # --- pgvector VectorStore queries ---
        if "select 1 as hit from document_chunks" in low:
            uid, col, did = int(params[0]), params[1], int(params[2])
            hit = any(
                v["user_id"] == uid and v["collection_name"] == col and v["document_id"] == did
                for v in self.chunks.values()
            )
            return _FakePgCursor([{"hit": 1}] if hit else [])
        if low.startswith("insert into document_chunks"):
            cid, uid, col, did, dname, pid, pnum, cidx, used_ocr, content, vec_lit, ca = params
            vec = json.loads(vec_lit)
            self.chunks[(int(uid), col, cid)] = {
                "chunk_id": cid,
                "user_id": int(uid),
                "collection_name": col,
                "document_id": int(did),
                "document_name": dname,
                "project_id": int(pid),
                "page_number": int(pnum),
                "chunk_index": int(cidx),
                "used_ocr": bool(used_ocr),
                "content": content,
                "embedding": vec,
                "created_at": ca,
            }
            return _FakePgCursor()
        if low.startswith("delete from document_chunks"):
            uid, col, did = int(params[0]), params[1], int(params[2])
            for key in [k for k, v in self.chunks.items() if k[0] == uid and k[1] == col and v["document_id"] == did]:
                self.chunks.pop(key, None)
            return _FakePgCursor()
        if low.startswith("update document_chunks set project_id ="):
            new_pid, uid, col, did = int(params[0]), int(params[1]), params[2], int(params[3])
            for k, v in self.chunks.items():
                if k[0] == uid and k[1] == col and v["document_id"] == did:
                    v["project_id"] = new_pid
            return _FakePgCursor()
        if "from document_chunks where" in low and "<=>" in low:
            qvec = json.loads(params[0])
            uid, col = int(params[1]), params[2]
            limit = int(params[-1])
            scored = []
            for v in self.chunks.values():
                if v["user_id"] != uid or v["collection_name"] != col:
                    continue
                if "document_id in" in low:
                    allowed = {int(x) for x in params[3:-2]}
                    if v["document_id"] not in allowed:
                        continue
                elif "project_id =" in low:
                    if v["project_id"] != int(params[3]):
                        continue
                e = v["embedding"]
                dot = sum(a * b for a, b in zip(qvec, e))
                norm_q = math.sqrt(sum(a * a for a in qvec)) or 1.0
                norm_e = math.sqrt(sum(b * b for b in e)) or 1.0
                sim = dot / (norm_q * norm_e)
                scored.append({**v, "similarity": sim})
            scored.sort(key=lambda r: r["similarity"], reverse=True)
            return _FakePgCursor(scored[:limit])
        if "from document_chunks where" in low:
            uid, col = int(params[0]), params[1]
            rows = [v for v in self.chunks.values() if v["user_id"] == uid and v["collection_name"] == col]
            if "document_id in" in low:
                allowed = {int(x) for x in params[2:]}
                rows = [r for r in rows if r["document_id"] in allowed]
            elif "project_id =" in low:
                pid = int(params[2])
                rows = [r for r in rows if r["project_id"] == pid]
            rows.sort(key=lambda r: (r["document_id"], r["page_number"], r["chunk_index"]))
            return _FakePgCursor(rows)

        return _FakePgCursor()

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        pass


def test_postgres_url_helpers_and_placeholder_conversion():
    assert is_postgres_url("postgresql://user:Secret123@db.example.supabase.co:5432/postgres") is True
    assert is_postgres_url("postgres://user:Secret123@host/db") is True
    assert is_postgres_url("") is False

    redacted = sanitize_db_url("postgresql://postgres:MyTopSecretPw!@db.supabase.co:5432/postgres?sslmode=require")
    assert "MyTopSecretPw!" not in redacted
    assert "postgres:***@db.supabase.co:5432/postgres" in redacted

    converted = to_pg_placeholders("SELECT * FROM docs WHERE a = ? AND note = 'is this?' AND b = ?")
    assert converted == "SELECT * FROM docs WHERE a = %s AND note = 'is this?' AND b = %s"

    conflict = RuntimeError("duplicate key value violates unique constraint")
    assert is_unique_violation(conflict) is True


def test_auth_and_db_manager_postgres_multi_user_isolation():
    shared_pg = _FakePgConnection()
    db_url = "postgresql://postgres:HiddenPass@db.supabase.co:6543/postgres?sslmode=require"

    auth = AuthManager(database_url=db_url, connection_factory=lambda: shared_pg)
    assert auth.backend == "postgres"
    assert "HiddenPass" not in auth.get_backend_summary()

    reg = auth.register_user("Dr. Priya", "priya@uni.edu", "SecurePass9")
    assert reg["success"] is True
    assert reg["user"]["user_id"] == 1
    dup = auth.register_user("Dr. Priya 2", "priya@uni.edu", "SecurePass9")
    assert dup["success"] is False

    login = auth.authenticate_user("PRIYA@uni.edu", "SecurePass9")
    assert login["success"] is True
    assert login["user"]["user_id"] == 1

    # Two isolated users sharing the same Postgres instance
    db1 = DatabaseManager(database_url=db_url, user_id=1, connection_factory=lambda: shared_pg)
    db2 = DatabaseManager(database_url=db_url, user_id=2, connection_factory=lambda: shared_pg)
    assert db1.backend == "postgres"
    assert "HiddenPass" not in db1.get_backend_summary()

    doc_id = db1.create_document(
        project_id=db1.list_projects()[0]["id"],
        original_filename="cloud_paper.pdf",
        stored_filename="abc_cloud_paper.pdf",
        file_path="data/user_1/uploads/abc_cloud_paper.pdf",
        file_hash="hash_cloud_1",
        file_size_bytes=1234,
    )
    pages_payload = PDFProcessor.serialize_pages_json([PageText(page_number=1, text="Cloud RAG findings.", char_count=19)])
    db1.update_document_processing(
        document_id=doc_id,
        status="indexed",
        page_count=1,
        chunk_count=1,
        title="Cloud Persistence in RAG",
        pages_json=pages_payload,
    )

    assert db1.get_dashboard_stats()["indexed_documents"] == 1
    assert db2.get_dashboard_stats()["indexed_documents"] == 0

    db1.set_setting("theme", "light")
    assert db1.get_setting("theme") == "light"
    assert db2.get_setting("theme", "dark") == "dark"

    # Simulated container restart: local disk file is missing, yet pages load cleanly from Postgres pages_json
    doc_rec = db1.get_document(doc_id)
    assert doc_rec is not None
    doc_rec["extracted_text_path"] = "/nonexistent/ephemeral/doc_1_pages.json"
    restored_pages = PDFProcessor.load_pages_for_document(doc_rec)
    assert len(restored_pages) == 1
    assert restored_pages[0].text == "Cloud RAG findings."


def test_vector_store_backend_flag_and_pgvector_operations(tmp_path: Path, monkeypatch):
    shared_pg = _FakePgConnection()
    pg_url = "postgresql://postgres:HiddenPass@db.supabase.co:6543/postgres"

    # 1. Config flag 'chroma' keeps ChromaDB even when DATABASE_URL is configured
    monkeypatch.setenv("DATABASE_URL", pg_url)
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "chroma")
    vs_chroma = VectorStore(
        persist_dir=tmp_path / "chroma_forced",
        collection_name="forced_chroma",
        backend="chroma",
    )
    assert vs_chroma.backend_name == "chroma"

    # 2. Config flag 'pgvector' uses Supabase pgvector and preserves user/collection isolation
    vs_u1 = VectorStore(
        collection_name="scholarsync_user_1",
        backend="pgvector",
        database_url=pg_url,
        embedding_dim=4,
        user_id=1,
        pg_connection_factory=lambda: shared_pg,
    )
    vs_u2 = VectorStore(
        collection_name="scholarsync_user_2",
        backend="pgvector",
        database_url=pg_url,
        embedding_dim=4,
        user_id=2,
        pg_connection_factory=lambda: shared_pg,
    )
    assert vs_u1.backend_name == "pgvector"
    assert "HiddenPass" not in vs_u1.get_backend_summary()

    chunks_u1 = [
        TextChunk("c1", document_id=10, document_name="p1.pdf", project_id=1, page_number=1, chunk_index=0, text="Dense vector text."),
        TextChunk("c2", document_id=10, document_name="p1.pdf", project_id=1, page_number=2, chunk_index=1, text="Unrelated cooking text."),
    ]
    embs_u1 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    assert vs_u1.add_chunks(chunks_u1, embs_u1) == 2
    assert vs_u1.count() == 2
    assert vs_u1.has_document_chunks(10) is True
    assert vs_u2.count() == 0

    hits = vs_u1.query([0.95, 0.05, 0.0, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].similarity > 0.9

    vs_u1.update_document_project(10, 42)
    fetched = vs_u1.get_document_chunks(10)
    assert len(fetched) == 2
    assert all(c.project_id == 42 for c in fetched)

    vs_u1.delete_document(10)
    assert vs_u1.count() == 0
