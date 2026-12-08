"""Identidades, sesiones revocables y límites de acceso compartidos por los workers."""

from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from werkzeug.security import check_password_hash, generate_password_hash


class AuthStore:
    def __init__(self, database):
        self.database = database
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS auth_sessions_expiry ON auth_sessions(expires_at);
                CREATE TABLE IF NOT EXISTS auth_limits (
                    bucket TEXT PRIMARY KEY,
                    attempts INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def normalize_email(email):
        return email.strip().casefold()

    def register(self, name, email, password):
        name, email = name.strip(), self.normalize_email(email)
        if not name or len(name) > 100:
            raise ValueError("Escribe tu nombre, con un máximo de 100 caracteres.")
        if len(email) > 254 or not re.fullmatch(r"[^\s@\x00-\x1f]+@[^\s@.]+(?:\.[^\s@.]+)+", email):
            raise ValueError("Escribe una dirección de correo válida.")
        if not 15 <= len(password) <= 128:
            raise ValueError("Usa una contraseña de entre 15 y 128 caracteres. Puedes usar una frase.")
        user_id = secrets.token_hex(16)
        password_hash = generate_password_hash(password, method="scrypt")
        try:
            with self.connect() as db:
                db.execute(
                    "INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (user_id, name, email, password_hash, datetime.now(UTC).isoformat()),
                )
        except sqlite3.IntegrityError:
            raise ValueError("No se pudo crear la cuenta con esos datos. Prueba iniciar sesión.") from None
        return {"id": user_id, "name": name, "email": email}

    def authenticate(self, email, password):
        with self.connect() as db:
            row = db.execute("SELECT * FROM users WHERE email=?", (self.normalize_email(email),)).fetchone()
        # El mismo trabajo criptográfico para correos existentes y desconocidos.
        password_hash = row["password_hash"] if row else _DUMMY_HASH
        valid = check_password_hash(password_hash, password if len(password) <= 128 else "")
        if not row or not valid or len(password) > 128:
            return None
        return {key: row[key] for key in ("id", "name", "email")}

    def new_session(self, user_id, lifetime):
        token = secrets.token_urlsafe(32)
        now = datetime.now(UTC)
        with self.connect() as db:
            db.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now.isoformat(),))
            db.execute(
                "INSERT INTO auth_sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                (_digest(token), user_id, (now + lifetime).isoformat()),
            )
        return token

    def session_user(self, token):
        if not isinstance(token, str) or not token:
            return None
        with self.connect() as db:
            row = db.execute(
                """SELECT u.id, u.name, u.email FROM auth_sessions s JOIN users u ON u.id=s.user_id
                   WHERE s.token_hash=? AND s.expires_at > ?""",
                (_digest(token), datetime.now(UTC).isoformat()),
            ).fetchone()
        return dict(row) if row else None

    def revoke(self, token):
        if token:
            with self.connect() as db:
                db.execute("DELETE FROM auth_sessions WHERE token_hash=?", (_digest(token),))

    def consume_limits(self, limits):
        """Reserva atómica: cada límite es (clave, intentos máximos, segundos)."""
        now = int(time.time())
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM auth_limits WHERE expires_at <= ?", (now,))
            for key, maximum, seconds in limits:
                bucket = _digest(key)
                row = db.execute("SELECT * FROM auth_limits WHERE bucket=?", (bucket,)).fetchone()
                if row and row["attempts"] >= maximum:
                    return max(1, row["expires_at"] - now)
            for key, maximum, seconds in limits:
                db.execute(
                    """INSERT INTO auth_limits (bucket, attempts, expires_at) VALUES (?, 1, ?)
                       ON CONFLICT(bucket) DO UPDATE SET attempts=attempts+1""",
                    (_digest(key), now + seconds),
                )
        return 0


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


_DUMMY_HASH = generate_password_hash(secrets.token_urlsafe(32), method="scrypt")
SESSION_LIFETIME = timedelta(hours=8)
