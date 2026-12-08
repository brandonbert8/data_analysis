"""Conversaciones y turnos durables en la misma base SQLite del producto."""

from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from umsa.storage import _json_safe


class ChatBusy(ValueError):
    """Un turno ya está en curso o la conversación cambió."""


class ChatStore:
    def __init__(self, database):
        self.database = database
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    search_only INTEGER NOT NULL,
                    semantic INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL DEFAULT '',
                    sources TEXT NOT NULL DEFAULT '[]',
                    usage TEXT NOT NULL DEFAULT '{}',
                    model TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL CHECK(status IN ('pending', 'complete', 'failed')),
                    error TEXT NOT NULL DEFAULT '',
                    lease TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chat_turns_conversation
                    ON chat_turns(conversation_id, created_at, id);
            """)
            db.execute("BEGIN IMMEDIATE")
            if "owner_id" not in {row[1] for row in db.execute("PRAGMA table_info(conversations)")}:
                db.execute("ALTER TABLE conversations ADD COLUMN owner_id TEXT REFERENCES users(id)")
            db.execute(
                "CREATE INDEX IF NOT EXISTS conversations_owner ON conversations(owner_id, updated_at)"
            )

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

    def create(self, ident, question, scope, filename, search_only, semantic, *, owner_id):
        if not owner_id:
            raise ValueError("La conversación necesita un propietario.")
        now = datetime.now(UTC).isoformat()
        with self.connect() as db:
            db.execute(
                """INSERT OR IGNORE INTO conversations
                   (id, title, scope, filename, search_only, semantic, created_at, updated_at, owner_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ident,
                    " ".join(question.split())[:90],
                    scope,
                    filename,
                    int(search_only),
                    int(semantic),
                    now,
                    now,
                    owner_id,
                ),
            )
        # Un request_id enviado por otro usuario nunca recupera una conversación ajena.
        return self.conversation(ident, owner_id=owner_id)

    def conversations(self, owner_id, page=1, limit=20):
        with self.connect() as db:
            total = db.execute("SELECT COUNT(*) FROM conversations WHERE owner_id=?", (owner_id,)).fetchone()[
                0
            ]
            rows = db.execute(
                """SELECT * FROM conversations WHERE owner_id=?
                   ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?""",
                (owner_id, limit, (page - 1) * limit),
            ).fetchall()
        return [dict(row) for row in rows], total

    def conversation(self, ident, *, owner_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM conversations WHERE id = ? AND owner_id = ?", (ident, owner_id)
            ).fetchone()
        if row is None:
            raise ValueError("La conversación no existe.")
        return dict(row)

    def turns(self, ident, *, owner_id):
        self.conversation(ident, owner_id=owner_id)
        with self.connect() as db:
            # Una petición interrumpida no bloquea para siempre la conversación.
            self._expire(db, ident)
            rows = db.execute(
                "SELECT * FROM chat_turns WHERE conversation_id = ? ORDER BY created_at, id", (ident,)
            ).fetchall()
        turns = []
        for row in rows:
            turn = dict(row)
            turn.pop("lease")
            turn["sources"] = json.loads(turn["sources"])
            turn["usage"] = json.loads(turn["usage"])
            turns.append(turn)
        return turns

    def _expire(self, db, ident):
        cutoff = (datetime.now(UTC) - timedelta(minutes=15)).isoformat()
        db.execute(
            """UPDATE chat_turns SET status='failed', error=?
               WHERE conversation_id=? AND status='pending' AND started_at < ?""",
            ("La respuesta se interrumpió. Puedes reintentar la pregunta.", ident, cutoff),
        )

    def claim(self, ident, turn_id, question, *, owner_id):
        """Reserva un turno, sin mantener transacciones abiertas durante llamadas de IA."""
        self.conversation(ident, owner_id=owner_id)
        now, lease = datetime.now(UTC).isoformat(), secrets.token_hex(16)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._expire(db, ident)
            old = db.execute("SELECT * FROM chat_turns WHERE id=?", (turn_id,)).fetchone()
            if old and (old["conversation_id"] != ident or old["question"] != question):
                raise ChatBusy(
                    "Esta solicitud ya se utilizó. Recarga la conversación antes de enviar otra pregunta."
                )
            if old and old["status"] == "complete":
                return None
            if db.execute(
                "SELECT 1 FROM chat_turns WHERE conversation_id=? AND status='pending'", (ident,)
            ).fetchone():
                raise ChatBusy("Ya hay una respuesta en curso. Recarga la conversación en unos instantes.")
            if old:
                last = db.execute(
                    "SELECT id FROM chat_turns WHERE conversation_id=? ORDER BY created_at DESC, id DESC LIMIT 1",
                    (ident,),
                ).fetchone()[0]
                if last != turn_id:
                    raise ChatBusy(
                        "Esta pregunta tiene mensajes posteriores. Envíala como una pregunta nueva."
                    )
                db.execute(
                    "UPDATE chat_turns SET status='pending', error='', lease=?, started_at=? WHERE id=?",
                    (lease, now, turn_id),
                )
            else:
                db.execute(
                    """INSERT INTO chat_turns
                       (id, conversation_id, question, status, lease, created_at, started_at)
                       VALUES (?, ?, ?, 'pending', ?, ?, ?)""",
                    (turn_id, ident, question, lease, now, now),
                )
            db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, ident))
        return lease

    def complete(self, turn_id, lease, result, *, owner_id):
        payload = _json_safe(result)
        with self.connect() as db:
            changed = db.execute(
                """UPDATE chat_turns SET status='complete', answer=?, sources=?, usage=?, model=?, mode=?
                   WHERE id=? AND lease=? AND status='pending'
                   AND conversation_id IN (SELECT id FROM conversations WHERE owner_id=?)""",
                (
                    payload["answer"],
                    json.dumps(payload.get("sources", []), ensure_ascii=False, allow_nan=False),
                    json.dumps(payload.get("usage", {}), allow_nan=False),
                    payload.get("model", ""),
                    payload.get("mode", ""),
                    turn_id,
                    lease,
                    owner_id,
                ),
            ).rowcount
            if not changed:
                raise ChatBusy("La solicitud ya no está activa. Recarga la conversación.")
            db.execute(
                """UPDATE conversations SET updated_at=? WHERE id=
                       (SELECT conversation_id FROM chat_turns WHERE id=?)""",
                (datetime.now(UTC).isoformat(), turn_id),
            )

    def fail(self, turn_id, lease, message, *, owner_id):
        with self.connect() as db:
            db.execute(
                """UPDATE chat_turns SET status='failed', error=? WHERE id=? AND lease=? AND status='pending'
                   AND conversation_id IN (SELECT id FROM conversations WHERE owner_id=?)""",
                (message, turn_id, lease, owner_id),
            )

    def history(self, ident, *, owner_id):
        messages = []
        for turn in self.turns(ident, owner_id=owner_id):
            if turn["status"] == "complete":
                messages.extend(
                    [
                        {"role": "user", "content": turn["question"]},
                        {"role": "assistant", "content": turn["answer"], "sources": turn["sources"]},
                    ]
                )
        return messages

    def delete(self, ident, *, owner_id):
        self.conversation(ident, owner_id=owner_id)
        with self.connect() as db:
            if db.execute(
                "SELECT 1 FROM chat_turns WHERE conversation_id=? AND status='pending'", (ident,)
            ).fetchone():
                raise ChatBusy("Espera a que termine la respuesta antes de eliminar la conversación.")
            db.execute("DELETE FROM conversations WHERE id=? AND owner_id=?", (ident, owner_id))
