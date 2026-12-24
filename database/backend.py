"""Database backend abstraction supporting local SQLite and remote PostgreSQL (Supabase)."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from urllib.parse import urlparse, urlunparse


def is_postgres_url(url: Optional[str]) -> bool:
    """Return True if ``url`` is a PostgreSQL connection URI."""
    cleaned = (url or "").strip().lower()
    return cleaned.startswith("postgresql://") or cleaned.startswith("postgres://")


def sanitize_db_url(url: Optional[str]) -> str:
    """Return a masked PostgreSQL URL safe for UI diagnostics or logs (password stripped)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if not parsed.scheme:
            return "[REDACTED]"
        host_part = parsed.hostname or "postgres"
        if parsed.port:
            host_part = f"{host_part}:{parsed.port}"
        if parsed.username:
            auth = f"{parsed.username}:***@"
        else:
            auth = ""
        netloc = f"{auth}{host_part}"
        return urlunparse((parsed.scheme, netloc, parsed.path or "", "", "", ""))
    except Exception:
        return "postgresql://***"


def to_pg_placeholders(sql: str) -> str:
    """Convert SQLite ``?`` parameter placeholders outside single-quoted literals to ``%s``."""
    out: list[str] = []
    in_single_quote = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single_quote and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single_quote = not in_single_quote
            i += 1
            continue
        if ch == "?" and not in_single_quote:
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def is_unique_violation(exc: Exception) -> bool:
    """Detect UNIQUE / primary-key constraint violations across SQLite and PostgreSQL drivers."""
    if isinstance(exc, sqlite3.IntegrityError):
        return True
    sqlstate = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
    if str(sqlstate or "") == "23505":
        return True
    msg = str(exc).lower()
    return "unique constraint" in msg or "duplicate key value" in msg


class UnifiedConnection:
    """Thin wrapper normalizing SQLite and psycopg3 connections behind a consistent interface."""

    def __init__(self, raw_conn: Any, backend: str) -> None:
        self._conn = raw_conn
        self.backend = backend

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        if self.backend == "postgres":
            pg_sql = to_pg_placeholders(sql)
            return self._conn.execute(pg_sql, tuple(params) if params else ())
        return self._conn.execute(sql, tuple(params) if params else ())

    def insert(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> int:
        """Execute an INSERT statement and return the newly inserted integer primary key."""
        clean_sql = sql.strip().rstrip(";")
        if self.backend == "postgres":
            if not re.search(r"\bRETURNING\b", clean_sql, flags=re.IGNORECASE):
                clean_sql = f"{clean_sql} RETURNING id"
            pg_sql = to_pg_placeholders(clean_sql)
            cur = self._conn.execute(pg_sql, tuple(params) if params else ())
            row = cur.fetchone()
            if row is None:
                return 0
            return int(row["id"] if isinstance(row, dict) else row[0])
        cur = self._conn.execute(clean_sql, tuple(params) if params else ())
        return int(cur.lastrowid)

    def executescript(self, script: str) -> None:
        if self.backend == "sqlite":
            self._conn.executescript(script)
            return
        # Execute non-empty DDL statements sequentially on Postgres
        for stmt in script.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                self._conn.execute(cleaned)


@contextmanager
def open_db_connection(
    backend: str,
    db_path: Optional[Path] = None,
    database_url: str = "",
    foreign_keys: bool = True,
    connection_factory: Optional[Callable[[], Any]] = None,
) -> Iterator[UnifiedConnection]:
    """Yield a transactional ``UnifiedConnection`` for either SQLite or PostgreSQL."""
    if backend == "postgres":
        if connection_factory is not None:
            raw_conn = connection_factory()
        else:
            import psycopg
            from psycopg.rows import dict_row

            conn_kwargs: dict[str, Any] = {"row_factory": dict_row, "connect_timeout": 15}
            raw_conn = psycopg.connect(database_url, **conn_kwargs)
        wrapped = UnifiedConnection(raw_conn, backend="postgres")
        try:
            yield wrapped
            raw_conn.commit()
        except Exception:
            raw_conn.rollback()
            raise
        finally:
            raw_conn.close()
        return

    if db_path is None:
        raise ValueError("db_path is required when using the SQLite backend.")
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    if foreign_keys:
        conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 15000;")
    wrapped = UnifiedConnection(conn, backend="sqlite")
    try:
        yield wrapped
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
