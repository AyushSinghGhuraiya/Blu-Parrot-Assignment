"""
frontend/db.py
==============
SQLite storage for chat sessions and messages.

Two tables:
  sessions  — one row per conversation thread (thread_id, user_id, title, created_at)
  messages  — one row per message (thread_id, role, content, source, created_at)

This makes sessions persistent across Streamlit restarts.
The actual RAG memory lives in pipeline.py's FAISS store — this is purely for the UI.
"""

import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "db" / "chat_history.db"


def _conn() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    """Create tables if they don't exist. Safe to call on every startup."""
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                thread_id  TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL,
                title      TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id  TEXT NOT NULL,
                role       TEXT NOT NULL,      -- 'user' or 'assistant'
                content    TEXT NOT NULL,
                source     TEXT DEFAULT '',    -- 'youtube', 'wiki', 'hybrid', 'fallback'
                created_at TEXT NOT NULL,
                FOREIGN KEY (thread_id) REFERENCES sessions(thread_id)
            )
        """)


def create_session(user_id: str, thread_id: str, title: str) -> None:
    """Insert a new session. Title is set to the user's first message."""
    with _conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sessions VALUES (?, ?, ?, ?)",
            (thread_id, user_id, title, datetime.now().isoformat()),
        )


def get_sessions(user_id: str) -> list[dict]:
    """Return all sessions for a user, newest first."""
    with _conn() as conn:
        rows = conn.execute(
            """SELECT thread_id, title, created_at
               FROM sessions
               WHERE user_id = ?
               ORDER BY created_at DESC""",
            (user_id,),
        ).fetchall()
    return [{"thread_id": r[0], "title": r[1], "created_at": r[2]} for r in rows]


def save_message(thread_id: str, role: str, content: str, source: str = "") -> None:
    """Append one message to a thread."""
    with _conn() as conn:
        conn.execute(
            "INSERT INTO messages (thread_id, role, content, source, created_at) VALUES (?, ?, ?, ?, ?)",
            (thread_id, role, content, source, datetime.now().isoformat()),
        )


def get_messages(thread_id: str) -> list[dict]:
    """Return all messages in a thread, oldest first."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT role, content, source FROM messages WHERE thread_id = ? ORDER BY id",
            (thread_id,),
        ).fetchall()
    return [{"role": r[0], "content": r[1], "source": r[2]} for r in rows]


def delete_session(thread_id: str) -> None:
    """Delete a session and all its messages."""
    with _conn() as conn:
        conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
        conn.execute("DELETE FROM sessions  WHERE thread_id = ?", (thread_id,))
