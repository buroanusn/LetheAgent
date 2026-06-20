from __future__ import annotations

from datetime import datetime

from lethe_agent.models import MemoryCard
from lethe_agent.store.chroma_store import ChromaStore
from lethe_agent.store.sqlite_store import SQLiteStore


class AnamnesisRetriever:
    def __init__(self, sqlite: SQLiteStore, chroma: ChromaStore, embedder, fts_min_score: float = -5.0):
        self.sqlite = sqlite
        self.chroma = chroma
        self.embedder = embedder
        self.fts_min_score = fts_min_score

    def retrieve(
        self, query: str, user_id: str, top_k: int = 5
    ) -> list[MemoryCard]:
        query_embedding = self.embedder.embed(query)
        keywords = [w for w in query if w.strip()]

        semantic_results = self.chroma.query(user_id, query_embedding, n=top_k * 4)

        fts_ids_only = set()
        meaningful_keywords = [w for w in keywords if len(w) >= 2]
        if meaningful_keywords and len(query) >= 3:
            fts_results = self.sqlite.fts_search(user_id, meaningful_keywords, n=top_k * 2, min_score=self.fts_min_score)
            fts_ids_only = set(mid for mid, _ in fts_results)

        sem_ids = set(r["memory_id"] for r in semantic_results)
        fts_only = fts_ids_only - sem_ids

        all_ids = list(sem_ids | fts_only)
        if not all_ids:
            return []

        candidates = self.sqlite.get_memories_batch(all_ids)
        sem_map = {r["memory_id"]: r for r in semantic_results}

        for mem in candidates:
            mid = mem["memory_id"]
            sem = sem_map.get(mid, {})
            distance = sem.get("distance", 1.0)
            semantic_score = max(0.0, 1.0 - distance)

            in_semantic = mid in sem_map
            in_fts = mid in fts_only

            if in_semantic:
                mem["_final_score"] = semantic_score * (mem["strength"] * 0.7 + 1.0 * 0.3)
            elif in_fts:
                mem["_final_score"] = 0.3 * (mem["strength"] * 0.7 + 1.0 * 0.3)
            else:
                mem["_final_score"] = 0.0

        candidates.sort(key=lambda m: m["_final_score"], reverse=True)
        top = candidates[:top_k]

        for mem in top:
            boost = 0.1 * (1.0 / (1.0 + mem["access_count"] + 1))
            self.sqlite.record_access(mem["memory_id"], strength_boost=boost)

        return [MemoryCard.from_atom_raw(m, m["_final_score"]) for m in top]
