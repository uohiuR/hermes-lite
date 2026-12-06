"""SQLite-backed conversation history with optional full-text search."""

import json
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from hermes_lite._compat import UTC


class SessionStore:
    """Append-only session and message storage, safe to share between agent threads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._create_schema()

    def _create_schema(self) -> None:
        with self._lock:
            self._connection.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    parent_id TEXT REFERENCES sessions(id),
                    source TEXT NOT NULL DEFAULT 'agent',
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    model TEXT
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    tool_calls TEXT,
                    tool_name TEXT,
                    ts TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_session_id ON messages(session_id, id);
                CREATE INDEX IF NOT EXISTS sessions_started_at ON sessions(started_at DESC);
            """)
            try:
                self._connection.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                        message_id UNINDEXED, session_id UNINDEXED, content
                    )
                """)
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            self._connection.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def create_session(self, title: str = "", parent_id: str | None = None,
                       source: str = "agent", model: str | None = None) -> str:
        session_id = uuid.uuid4().hex
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO sessions(id,title,parent_id,source,started_at,model) VALUES(?,?,?,?,?,?)",
                (session_id, title, parent_id, source, self._now(), model),
            )
        return session_id

    def append_message(self, session_id: str, role: str, content: Any = "",
                       tool_calls: list[dict[str, Any]] | None = None,
                       tool_name: str | None = None) -> int:
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
        calls = json.dumps(tool_calls, ensure_ascii=False, default=str) if tool_calls else None
        timestamp = self._now()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO messages(session_id,role,content,tool_calls,tool_name,ts) VALUES(?,?,?,?,?,?)",
                (session_id, role, text or "", calls, tool_name, timestamp),
            )
            message_id = int(cursor.lastrowid)
            if role == "user":
                self._connection.execute(
                    "UPDATE sessions SET title=substr(?,1,120) WHERE id=? AND title=''",
                    (text.strip().replace("\n", " "), session_id),
                )
            if self._fts_enabled:
                try:
                    self._connection.execute(
                        "INSERT INTO messages_fts(message_id,session_id,content) VALUES(?,?,?)",
                        (message_id, session_id, text or ""),
                    )
                except sqlite3.OperationalError:
                    self._fts_enabled = False
            return message_id

    def end_session(self, session_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute("UPDATE sessions SET ended_at=? WHERE id=? AND ended_at IS NULL",
                                     (self._now(), session_id))

    def search(self, query: str, exclude_session_id: str | None = None,
               limit: int = 20) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        bounded_limit = max(1, min(int(limit), 100))
        with self._lock:
            if self._fts_enabled:
                try:
                    escaped = query.replace('"', '""')
                    rows = self._connection.execute(
                        """SELECT m.*,s.title AS session_title,s.started_at AS session_started_at
                           FROM messages_fts f JOIN messages m ON m.id=CAST(f.message_id AS INTEGER)
                           JOIN sessions s ON s.id=m.session_id
                           WHERE messages_fts MATCH ? AND (? IS NULL OR m.session_id != ?)
                           ORDER BY m.id DESC LIMIT ?""",
                        (f'"{escaped}"', exclude_session_id, exclude_session_id, bounded_limit),
                    ).fetchall()
                    return [self._message_row(row) for row in rows]
                except sqlite3.OperationalError:
                    self._fts_enabled = False
            rows = self._connection.execute(
                """SELECT m.*,s.title AS session_title,s.started_at AS session_started_at
                   FROM messages m JOIN sessions s ON s.id=m.session_id
                   WHERE m.content LIKE ? AND (? IS NULL OR m.session_id != ?)
                   ORDER BY m.id DESC LIMIT ?""",
                (f"%{query}%", exclude_session_id, exclude_session_id, bounded_limit),
            ).fetchall()
            return [self._message_row(row) for row in rows]

    def read_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            session = self._connection.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if session is None:
                return None
            rows = self._connection.execute("SELECT * FROM messages WHERE session_id=? ORDER BY id",
                                            (session_id,)).fetchall()
            return {"session": dict(session), "messages": [self._message_row(row) for row in rows]}

    def recent_sessions(self, limit: int = 20,
                        exclude_session_id: str | None = None) -> list[dict[str, Any]]:
        bounded_limit = max(1, min(int(limit), 100))
        with self._lock:
            rows = self._connection.execute(
                """SELECT s.*,COUNT(m.id) AS message_count FROM sessions s
                   LEFT JOIN messages m ON m.session_id=s.id
                   WHERE (? IS NULL OR s.id != ?)
                   GROUP BY s.id ORDER BY s.started_at DESC LIMIT ?""",
                (exclude_session_id, exclude_session_id, bounded_limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def scroll(self, session_id: str, around_message_id: int,
               before: int = 5, after: int = 5) -> list[dict[str, Any]]:
        before_count = max(0, min(int(before), 50))
        after_count = max(0, min(int(after), 50))
        with self._lock:
            target = self._connection.execute(
                "SELECT id FROM messages WHERE session_id=? AND id=?", (session_id, around_message_id)
            ).fetchone()
            if target is None:
                return []
            previous = self._connection.execute(
                "SELECT * FROM messages WHERE session_id=? AND id<=? ORDER BY id DESC LIMIT ?",
                (session_id, around_message_id, before_count + 1),
            ).fetchall()
            following = self._connection.execute(
                "SELECT * FROM messages WHERE session_id=? AND id>? ORDER BY id LIMIT ?",
                (session_id, around_message_id, after_count),
            ).fetchall()
            ordered = list(reversed(previous)) + list(following)
            return [self._message_row(row) for row in ordered]

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @staticmethod
    def _message_row(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        if result.get("tool_calls"):
            result["tool_calls"] = json.loads(result["tool_calls"])
        return result