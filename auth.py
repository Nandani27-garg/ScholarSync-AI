"""Multi-user authentication manager for ScholarSync AI (PostgreSQL / SQLite + PBKDF2-HMAC-SHA256)."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import shutil
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from config import get_config
from database.backend import (
    UnifiedConnection,
    is_postgres_url,
    is_unique_violation,
    open_db_connection,
    sanitize_db_url,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_HASH_ALGORITHM = "pbkdf2_sha256"
_HASH_ITERATIONS = 260_000
_MAX_FAILED_ATTEMPTS = 5
_LOCKOUT_SECONDS = 60


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def normalize_email(email: str) -> str:
    """Normalize an email address for case-insensitive comparison and storage."""
    return (email or "").strip().lower()


def hash_password(password: str, iterations: int = _HASH_ITERATIONS) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")
    salt = os.urandom(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{_HASH_ALGORITHM}${iterations}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    if not password or not stored_hash:
        return False
    try:
        algo, iter_str, salt_hex, digest_hex = stored_hash.split("$", 3)
        if algo != _HASH_ALGORITHM:
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False

    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


class AuthManager:
    """Manages user registration, rate-limited authentication, and isolated guest sessions in Postgres or SQLite."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        database_url: Optional[str] = None,
        connection_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        cfg = get_config()
        resolved_url = cfg.database_url if (database_url is None and db_path is None) else (database_url or "")
        self.database_url = resolved_url.strip()
        self.connection_factory = connection_factory
        self.backend = "postgres" if (connection_factory is not None or is_postgres_url(self.database_url)) else "sqlite"
        self.db_path = Path(db_path) if db_path else cfg.auth_db_path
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
            foreign_keys=False,
            connection_factory=self.connection_factory,
        ) as conn:
            yield conn

    def _init_schema(self) -> None:
        with self.connection() as conn:
            if self.backend == "postgres":
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        full_name TEXT NOT NULL,
                        email TEXT NOT NULL UNIQUE,
                        password_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

                    CREATE TABLE IF NOT EXISTS login_attempts (
                        email TEXT PRIMARY KEY,
                        failed_count INTEGER NOT NULL DEFAULT 0,
                        locked_until DOUBLE PRECISION NOT NULL DEFAULT 0.0
                    );
                    """
                )
            else:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        full_name TEXT NOT NULL,
                        email TEXT NOT NULL UNIQUE,
                        password_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

                    CREATE TABLE IF NOT EXISTS login_attempts (
                        email TEXT PRIMARY KEY,
                        failed_count INTEGER NOT NULL DEFAULT 0,
                        locked_until REAL NOT NULL DEFAULT 0.0
                    );
                    """
                )

    @staticmethod
    def _row_to_user(row: Any) -> dict[str, Any]:
        email = str(row["email"])
        return {
            "user_id": int(row["id"]),
            "full_name": str(row["full_name"]),
            "email": email,
            "created_at": str(row["created_at"]),
            "is_guest": email.endswith("@demo.scholarsync.local"),
        }

    def email_exists(self, email: str) -> bool:
        norm = normalize_email(email)
        if not norm:
            return False
        with self.connection() as conn:
            row = conn.execute("SELECT 1 FROM users WHERE email = ?", (norm,)).fetchone()
            return row is not None

    def count_users(self) -> int:
        with self.connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return int(row["cnt"]) if row else 0

    def get_user_by_id(self, user_id: int) -> Optional[dict[str, Any]]:
        try:
            uid = int(user_id)
        except (TypeError, ValueError):
            return None
        with self.connection() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
                (uid,),
            ).fetchone()
            return self._row_to_user(row) if row else None

    def register_user(self, full_name: str, email: str, password: str) -> dict[str, Any]:
        """Validate inputs, hash password securely, and create a new user account."""
        clean_name = (full_name or "").strip()
        clean_email = normalize_email(email)

        if len(clean_name) < 2:
            return {"success": False, "error": "Please enter your full name (at least 2 characters)."}
        if len(clean_name) > 100:
            return {"success": False, "error": "Full name must be 100 characters or fewer."}
        if not clean_email or not _EMAIL_RE.match(clean_email):
            return {"success": False, "error": "Please enter a valid email address."}
        if len(password or "") < 6:
            return {"success": False, "error": "Password must be at least 6 characters long."}

        pw_hash = hash_password(password)
        now = _utc_now()
        try:
            with self.connection() as conn:
                user_id = conn.insert(
                    "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (clean_name, clean_email, pw_hash, now),
                )
        except Exception as exc:
            if is_unique_violation(exc):
                return {"success": False, "error": "An account with this email already exists."}
            raise

        user = {
            "user_id": user_id,
            "full_name": clean_name,
            "email": clean_email,
            "created_at": now,
            "is_guest": False,
        }
        return {"success": True, "user": user, "message": "Account created successfully."}

    def authenticate_user(self, email: str, password: str) -> dict[str, Any]:
        """Verify email and password against SQLite user records with lockout protection."""
        clean_email = normalize_email(email)
        if not clean_email or not password:
            return {"success": False, "error": "Please enter both email and password."}

        now_ts = time.time()
        with self.connection() as conn:
            attempt_row = conn.execute(
                "SELECT failed_count, locked_until FROM login_attempts WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if attempt_row and float(attempt_row["locked_until"]) > now_ts:
                remaining = int(max(1, float(attempt_row["locked_until"]) - now_ts))
                return {
                    "success": False,
                    "error": f"Too many failed login attempts. Try again in {remaining} seconds.",
                }

            row = conn.execute(
                "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()

            valid = bool(row and verify_password(password, str(row["password_hash"])))
            if not valid:
                prev_count = int(attempt_row["failed_count"]) if attempt_row else 0
                if attempt_row and float(attempt_row["locked_until"]) <= now_ts and prev_count >= _MAX_FAILED_ATTEMPTS:
                    prev_count = 0
                new_count = prev_count + 1
                lock_until = (now_ts + _LOCKOUT_SECONDS) if new_count >= _MAX_FAILED_ATTEMPTS else 0.0
                conn.execute(
                    """
                    INSERT INTO login_attempts (email, failed_count, locked_until)
                    VALUES (?, ?, ?)
                    ON CONFLICT(email) DO UPDATE SET failed_count = excluded.failed_count, locked_until = excluded.locked_until
                    """,
                    (clean_email, new_count, lock_until),
                )
                return {"success": False, "error": "Invalid email or password."}

            conn.execute("DELETE FROM login_attempts WHERE email = ?", (clean_email,))

        return {"success": True, "user": self._row_to_user(row)}

    def create_demo_guest(self) -> dict[str, Any]:
        """Create a dedicated, isolated demo guest user record for one-click evaluation."""
        token = uuid.uuid4().hex[:10]
        guest_email = f"guest_{token}@demo.scholarsync.local"
        guest_name = f"Demo Guest ({token[:4].upper()})"
        pw_hash = hash_password(secrets.token_urlsafe(24))
        now = _utc_now()

        with self.connection() as conn:
            user_id = conn.insert(
                "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (guest_name, guest_email, pw_hash, now),
            )

        user = {
            "user_id": user_id,
            "full_name": guest_name,
            "email": guest_email,
            "created_at": now,
            "is_guest": True,
        }
        return {"success": True, "user": user, "message": "Signed in with an isolated Demo Guest workspace."}

    def cleanup_stale_guests(
        self,
        max_age_hours: int = 24,
        data_dir: Optional[Path] = None,
    ) -> int:
        """Delete expired Demo Guest user rows and their isolated workspace directories."""
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=max(1, int(max_age_hours)))).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
        base_data = Path(data_dir) if data_dir else get_config().data_dir
        removed = 0
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT id FROM users WHERE email {self._like_op} '%@demo.scholarsync.local' AND created_at < ?",
                (cutoff,),
            ).fetchall()
            guest_ids = [int(r["id"]) for r in rows]
            if guest_ids:
                placeholders = ",".join("?" for _ in guest_ids)
                conn.execute(f"DELETE FROM users WHERE id IN ({placeholders})", guest_ids)
                removed = len(guest_ids)

        for gid in guest_ids:
            guest_dir = base_data / f"user_{gid}"
            if guest_dir.exists() and guest_dir.is_dir():
                shutil.rmtree(guest_dir, ignore_errors=True)
        return removed
