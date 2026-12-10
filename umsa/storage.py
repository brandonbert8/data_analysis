"""Persistencia local de auditorías académicas."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from umsa import PIPELINE_VERSION
from umsa.auth_store import AuthStore


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


class AuditStore:
    def __init__(self, root: str | Path = "runtime"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "umsa_auditor.sqlite3"
        with self.connect() as db:
            # El cambio inicial de journal puede devolver BUSY sin respetar busy_timeout
            # si varios procesos WSGI arrancan sobre una base nueva al mismo tiempo.
            for attempt in range(8):
                try:
                    db.execute("PRAGMA journal_mode=WAL")
                    break
                except sqlite3.OperationalError as exc:
                    code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
                    if code not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} or attempt == 7:
                        raise
                    time.sleep(0.025 * 2**attempt)
        self.auth = AuthStore(self.database)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """CREATE TABLE IF NOT EXISTS audits (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    score REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    pipeline_version INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS audit_reviews (
                    audit_id TEXT PRIMARY KEY REFERENCES audits(id) ON DELETE CASCADE,
                    status TEXT NOT NULL DEFAULT 'pending',
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                )"""
            )
            if "owner_id" not in {row[1] for row in db.execute("PRAGMA table_info(audits)")}:
                # Los registros anteriores quedan sin dueño y fuera de todas las consultas de usuarios.
                db.execute("ALTER TABLE audits ADD COLUMN owner_id TEXT REFERENCES users(id)")
            db.execute("CREATE INDEX IF NOT EXISTS audits_owner ON audits(owner_id, created_at)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def save_audit(self, audit: dict, owner_id: str) -> str:
        if not owner_id:
            raise ValueError("El informe necesita un propietario.")
        payload = _json_safe(audit)
        ident = hashlib.sha256(
            (
                owner_id
                + "\0"
                + str(payload.get("archivo"))
                + json.dumps(payload, sort_keys=True, ensure_ascii=False)
            ).encode()
        ).hexdigest()[:24]
        with self.connect() as db:
            db.execute(
                """INSERT OR IGNORE INTO audits
                   (id, created_at, filename, score, verdict, pipeline_version, payload, owner_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ident,
                    datetime.now(UTC).isoformat(),
                    str(payload.get("archivo", "documento.pdf")),
                    float(payload.get("puntaje", 0.0)),
                    str(payload.get("veredicto", "")),
                    PIPELINE_VERSION,
                    json.dumps(payload, ensure_ascii=False),
                    owner_id,
                ),
            )
        return ident

    def save_ai_suggestions(self, ident: str, suggestions: str, owner_id: str) -> None:
        if not owner_id:
            raise ValueError("El informe necesita un propietario.")
        suggestions = str(suggestions).strip()
        if not suggestions or len(suggestions) > 8000:
            raise ValueError("Las sugerencias no son válidas.")
        with self.connect() as db:
            row = db.execute(
                "SELECT payload FROM audits WHERE id = ? AND owner_id = ?",
                (ident, owner_id),
            ).fetchone()
            if row is None:
                raise ValueError("El informe no existe.")
            payload = json.loads(row[0])
            payload["ai_suggestions"] = suggestions
            db.execute(
                "UPDATE audits SET payload = ? WHERE id = ? AND owner_id = ?",
                (json.dumps(payload, ensure_ascii=False), ident, owner_id),
            )

    def audits(self, owner_id: str) -> list[dict]:
        with self.connect() as db:
            records = db.execute(
                """SELECT a.id, a.created_at, a.filename, a.score, a.verdict,
                          COALESCE(r.status, 'pending')
                   FROM audits a LEFT JOIN audit_reviews r ON r.audit_id = a.id
                   WHERE a.owner_id = ? ORDER BY a.created_at DESC, a.id DESC""",
                (owner_id,),
            ).fetchall()
        return [
            {
                "id": ident,
                "created_at": created_at,
                "filename": filename,
                "score": score,
                "verdict": verdict,
                "status": status,
            }
            for ident, created_at, filename, score, verdict, status in records
        ]

    def record(self, ident: str, owner_id: str) -> dict:
        with self.connect() as db:
            row = db.execute(
                """SELECT a.created_at, a.pipeline_version, a.payload,
                          COALESCE(r.status, 'pending'), COALESCE(r.notes, '')
                   FROM audits a LEFT JOIN audit_reviews r ON r.audit_id = a.id
                   WHERE a.id = ? AND a.owner_id = ?""",
                (ident, owner_id),
            ).fetchone()
        if row is None:
            raise ValueError("El informe no existe.")
        return {
            "id": ident,
            "created_at": row[0],
            "pipeline_version": row[1],
            "payload": json.loads(row[2]),
            "status": row[3],
            "notes": row[4],
        }

    def review(self, ident: str, status: str, notes: str, owner_id: str) -> None:
        if status not in {"pending", "reviewed"} or len(notes) > 5000:
            raise ValueError("Revisa el estado y limita las notas a 5.000 caracteres.")
        self.record(ident, owner_id)
        with self.connect() as db:
            db.execute(
                """INSERT INTO audit_reviews (audit_id, status, notes, updated_at)
                   SELECT id, ?, ?, ? FROM audits WHERE id=? AND owner_id=?
                   ON CONFLICT(audit_id) DO UPDATE SET
                   status=excluded.status, notes=excluded.notes, updated_at=excluded.updated_at""",
                (status, notes.strip(), datetime.now(UTC).isoformat(), ident, owner_id),
            )

    def audit(self, ident: str, owner_id: str) -> dict:
        return self.record(ident, owner_id)["payload"]

    def delete_audit(self, ident: str, owner_id: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM audits WHERE id = ? AND owner_id = ?", (ident, owner_id))
