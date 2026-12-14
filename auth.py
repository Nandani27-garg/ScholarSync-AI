"""Multi-user authentication manager for ScholarSync AI (SQLite + PBKDF2-HMAC-SHA256)."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from config import get_config

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_HASH_ALGORITHM = "pbkdf2_sha256"
_HASH_ITERATIONS = 260_000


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
    """Manages user registration, credential verification, and isolated guest accounts in SQLite."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        cfg = get_config()
        self.db_path = Path(db_path) if db_path else cfg.auth_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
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
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
                """
            )

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> dict[str, Any]:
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
                cur = conn.execute(
                    "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (clean_name, clean_email, pw_hash, now),
                )
                user_id = int(cur.lastrowid)
        except sqlite3.IntegrityError:
            return {"success": False, "error": "An account with this email already exists."}

        user = {
            "user_id": user_id,
            "full_name": clean_name,
            "email": clean_email,
            "created_at": now,
            "is_guest": False,
        }
        return {"success": True, "user": user, "message": "Account created successfully."}

    def authenticate_user(self, email: str, password: str) -> dict[str, Any]:
        """Verify email and password against SQLite user records."""
        clean_email = normalize_email(email)
        if not clean_email or not password:
            return {"success": False, "error": "Please enter both email and password."}

        with self.connection() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()

        if not row or not verify_password(password, str(row["password_hash"])):
            return {"success": False, "error": "Invalid email or password."}

        return {"success": True, "user": self._row_to_user(row)}

    def create_demo_guest(self) -> dict[str, Any]:
        """Create a dedicated, isolated demo guest user record for one-click evaluation."""
        token = uuid.uuid4().hex[:10]
        guest_email = f"guest_{token}@demo.scholarsync.local"
        guest_name = f"Demo Guest ({token[:4].upper()})"
        pw_hash = hash_password(secrets.token_urlsafe(24))
        now = _utc_now()

        with self.connection() as conn:
            cur = conn.execute(
                "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (guest_name, guest_email, pw_hash, now),
            )
            user_id = int(cur.lastrowid)

        user = {
            "user_id": user_id,
            "full_name": guest_name,
            "email": guest_email,
            "created_at": now,
            "is_guest": True,
        }
        return {"success": True, "user": user, "message": "Signed in with an isolated Demo Guest workspace."}
