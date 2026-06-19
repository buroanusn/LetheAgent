from __future__ import annotations

from datetime import datetime

from lethe_agent.models import MemoryCard
from lethe_agent.store.chroma_store import ChromaStore
from lethe_agent.store.sqlite_store import SQLiteStore


class AnamnesisRetriever:
    def __init__(self, sqlite: SQLiteStore, chroma: ChromaStore, embedder):
        self.sqlite = sqlite
        self.chroma = chroma
        self.embedder = embedder

    def retrieve(
        self, query: str, user_id: str, top_k: int = 5
    ) -> list[MemoryCard]:
        query_embedding = self.embedder.embed(query)
        keywords = query.split()

        semantic_results = self.chroma.query(user_id, query_embedding, n=50)
        keyword_ids = self.sqlite.fts_search(user_id, keywords, n=20)

        candidate_ids = list(set(
            [r["memory_id"] for r in semantic_results] + keyword_ids
        ))

        if not candidate_ids:
            return []

        candidates = self.sqlite.get_memories_batch(candidate_ids)
        semantic_map = {r["memory_id"]: r for r in semantic_results}

        for mem in candidates:
            sem = semantic_map.get(mem["memory_id"], {})
            distance = sem.get("distance", 1.0)
            semantic_score = max(0.0, 1.0 - distance)

            last_accessed = mem.get("last_accessed_at", "")
            if last_accessed:
                days_since = (datetime.utcnow() - datetime.fromisoformat(last_accessed)).days
            else:
                days_since = 0
            access_bonus = 1.0 / (1.0 + max(days_since, 0))

            mem["_final_score"] = semantic_score * (mem["strength"] * 0.7 + access_bonus * 0.3)

        candidates.sort(key=lambda m: m["_final_score"], reverse=True)
        top = candidates[:top_k]

        for mem in top:
            boost = 0.1 * (1.0 / (1.0 + mem["access_count"] + 1))
            self.sqlite.record_access(mem["memory_id"], strength_boost=boost)

        return [MemoryCard.from_atom_raw(m, m["_final_score"]) for m in top]
