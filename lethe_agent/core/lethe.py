from __future__ import annotations

from datetime import datetime
from typing import Any

from lethe_agent.store.sqlite_store import SQLiteStore


class LetheManager:
    def __init__(self, sqlite: SQLiteStore):
        self.sqlite = sqlite

    def apply_time_decay(self, user_id: str):
        memories = self.sqlite.get_all_active(user_id)
        updates = []
        for mem in memories:
            days = (datetime.utcnow() - datetime.fromisoformat(mem["last_accessed_at"])).days
            new_strength = mem["importance"] / (1 + mem["decay_rate"] * days) ** mem["decay_alpha"]
            new_strength = max(0.01, min(1.0, new_strength))

            if new_strength < 0.05 and not mem["is_pinned"]:
                updates.append((mem["memory_id"], "archived", new_strength))
            else:
                updates.append((mem["memory_id"], "active", new_strength))

        self.sqlite.batch_update_status(updates)

    def detect_conflicts(
        self, user_id: str, new_facts: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        active = self.sqlite.get_all_active(user_id)
        conflicts = []
        for fact in new_facts:
            for mem in active:
                if self._is_semantic_conflict(fact.get("content", ""), mem["text"]):
                    conflicts.append({
                        "new_fact": fact,
                        "existing_memory_id": mem["memory_id"],
                        "existing_text": mem["text"],
                    })
        return conflicts

    def _is_semantic_conflict(self, new_text: str, existing_text: str) -> bool:
        new_lower = new_text.lower()
        exist_lower = existing_text.lower()
        if new_lower == exist_lower:
            return False
        new_words = set(new_lower.split())
        exist_words = set(exist_lower.split())
        overlap = len(new_words & exist_words) / max(len(new_words | exist_words), 1)
        return overlap > 0.5 and new_lower != exist_lower

    def compassionate_forget(self, user_id: str, query: str):
        active = self.sqlite.get_all_active(user_id)
        to_archive = []
        for mem in active:
            if query.lower() in mem["text"].lower():
                to_archive.append((mem["memory_id"], "archived", mem["strength"] * 0.1))
        self.sqlite.batch_update_status(to_archive)
