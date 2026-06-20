from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from typing import Any


class SQLiteStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        cur = self._conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                text TEXT NOT NULL,
                importance REAL NOT NULL DEFAULT 0.5,
                importance_std REAL DEFAULT 0.0,
                strength REAL NOT NULL DEFAULT 0.5,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                access_count INTEGER DEFAULT 0,
                decay_rate REAL DEFAULT 0.1,
                decay_alpha REAL DEFAULT 1.5,
                status TEXT DEFAULT 'active',
                source_session_id TEXT,
                source_doc TEXT,
                is_pinned INTEGER DEFAULT 0,
                metadata_json TEXT
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                text, content='memories', content_rowid='rowid'
            );

            CREATE INDEX IF NOT EXISTS idx_memories_user_strength
                ON memories(user_id, strength DESC);
            CREATE INDEX IF NOT EXISTS idx_memories_status
                ON memories(status);
        """)
        self._conn.commit()

    @staticmethod
    def _tokenize_cjk(text: str) -> str:
        result = re.sub(r"([\u4e00-\u9fff\u3400-\u4dbf])", r" \1 ", text)
        return re.sub(r"\s+", " ", result).strip()

    def upsert_memory(
        self,
        memory_id: str,
        user_id: str,
        text: str,
        importance: float,
        strength: float,
        status: str = "active",
        **kwargs,
    ):
        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO memories
               (memory_id, user_id, text, importance, strength, status,
                importance_std, source_session_id, source_doc, is_pinned, decay_rate, decay_alpha)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                memory_id, user_id, text, importance, strength, status,
                kwargs.get("importance_std", 0.0),
                kwargs.get("source_session_id"),
                kwargs.get("source_doc"),
                1 if kwargs.get("is_pinned") else 0,
                kwargs.get("decay_rate", 0.1),
                kwargs.get("decay_alpha", 1.5),
            ),
        )
        rowid = cur.execute("SELECT rowid FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        if rowid:
            cur.execute(
                "INSERT OR REPLACE INTO memories_fts(rowid, text) VALUES (?, ?)",
                (rowid[0], self._tokenize_cjk(text)),
            )
        self._conn.commit()

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE memory_id=?", (memory_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_memories_batch(self, memory_ids: list[str]) -> list[dict[str, Any]]:
        if not memory_ids:
            return []
        placeholders = ",".join("?" * len(memory_ids))
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE memory_id IN ({placeholders})",
            memory_ids,
        ).fetchall()
        return [dict(r) for r in rows]

    def fts_search(self, user_id: str, keywords: list[str], n: int = 20, min_score: float = -10.0) -> list[tuple[str, float]]:
        """FTS5 search with BM25 relevance scoring.

        Returns list of (memory_id, bm25_score) tuples, filtered by min_score.
        bm25() returns negative values (lower = more relevant), so min_score should be negative.
        """
        if not keywords:
            return []
        processed = [self._tokenize_cjk(kw) for kw in keywords]
        query = " OR ".join(processed)
        rows = self._conn.execute(
            """SELECT * FROM (
                SELECT m.memory_id, bm25(memories_fts) as score
                FROM memories m
                JOIN memories_fts f ON m.rowid = f.rowid
                WHERE memories_fts MATCH ? AND m.user_id = ? AND m.status = 'active'
            ) WHERE score >= ?
            ORDER BY score DESC
            LIMIT ?""",
            (query, user_id, min_score, n),
        ).fetchall()
        return [(r["memory_id"], r["score"]) for r in rows]

    def fts_search_ids(self, user_id: str, keywords: list[str], n: int = 20, min_score: float = -10.0) -> list[str]:
        """FTS5 search returning only memory_ids (backward compatible)."""
        return [mid for mid, _ in self.fts_search(user_id, keywords, n, min_score)]

    def record_access(self, memory_id: str, strength_boost: float = 0.0):
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE memories
               SET last_accessed_at = CURRENT_TIMESTAMP,
                   access_count = access_count + 1,
                   strength = MIN(1.0, strength + ?)
               WHERE memory_id = ?""",
            (strength_boost, memory_id),
        )
        self._conn.commit()

    def get_all_active(self, user_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE user_id=? AND status='active'",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def batch_update_status(self, updates: list[tuple[str, str, float]]):
        cur = self._conn.cursor()
        for memory_id, status, strength in updates:
            cur.execute(
                "UPDATE memories SET status=?, strength=? WHERE memory_id=?",
                (status, strength, memory_id),
            )
        self._conn.commit()

    def close(self):
        self._conn.close()
