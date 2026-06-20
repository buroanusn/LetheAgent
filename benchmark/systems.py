"""Memory systems for benchmark comparison."""
from __future__ import annotations

import os
import uuid
import hashlib
import math
from datetime import datetime, timedelta
from typing import Any

from lethe_agent.store.sqlite_store import SQLiteStore
from lethe_agent.store.chroma_store import ChromaStore
from lethe_agent.core.lethe import LetheManager


MODEL_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models_cache", "BAAI", "bge-small-zh-v1___5")


class BGEEmbedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(MODEL_CACHE)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text).tolist()


class NoMemorySystem:
    """Baseline: no memory at all."""
    name = "NoMemory"

    def __init__(self, tmp_dir: str):
        pass

    def ingest(self, text: str):
        pass

    def recall(self, query: str, top_k: int = 5) -> list[dict]:
        return []


class VectorOnlySystem:
    """Baseline: ChromaDB vector search only, no decay, no FTS5."""
    name = "VectorOnly"

    def __init__(self, tmp_dir: str):
        self.embedder = BGEEmbedder()
        self.chroma = ChromaStore(persist_dir=f"{tmp_dir}/chroma")

    def ingest(self, text: str):
        mid = f"mem_{uuid.uuid4().hex[:12]}"
        emb = self.embedder.embed(text)
        self.chroma.upsert(mid, "bench", emb, {"text": text})

    def recall(self, query: str, top_k: int = 5) -> list[dict]:
        emb = self.embedder.embed(query)
        results = self.chroma.query("bench", emb, n=top_k)
        return [{"memory_id": r["memory_id"], "text": r["metadata"].get("text", ""), "strength": 1.0} for r in results]


class VectorDecaySystem:
    """Baseline: ChromaDB + exponential decay (no FTS5, no test effect)."""
    name = "VectorDecay"

    def __init__(self, tmp_dir: str):
        self.embedder = BGEEmbedder()
        self.chroma = ChromaStore(persist_dir=f"{tmp_dir}/chroma")
        self.sqlite = SQLiteStore(db_path=f"{tmp_dir}/decay.db")

    def ingest(self, text: str):
        mid = f"mem_{uuid.uuid4().hex[:12]}"
        emb = self.embedder.embed(text)
        self.chroma.upsert(mid, "bench", emb, {"text": text})
        self.sqlite.upsert_memory(mid, "bench", text, 0.5, 0.5, "active")

    def recall(self, query: str, top_k: int = 5) -> list[dict]:
        emb = self.embedder.embed(query)
        results = self.chroma.query("bench", emb, n=top_k * 2)
        ids = [r["memory_id"] for r in results]
        if not ids:
            return []
        mems = self.sqlite.get_memories_batch(ids)
        mem_map = {m["memory_id"]: m for m in mems}
        output = []
        for r in results:
            mid = r["memory_id"]
            m = mem_map.get(mid, {})
            strength = m.get("strength", 0.5)
            output.append({"memory_id": mid, "text": r["metadata"].get("text", ""), "strength": strength})
        return output[:top_k]

    def apply_decay(self, days: int):
        for mem in self.sqlite.get_all_active("bench"):
            new_s = mem["importance"] * math.exp(-0.05 * days)
            new_s = max(0.01, min(1.0, new_s))
            status = "archived" if new_s < 0.05 else "active"
            self.sqlite.batch_update_status([(mem["memory_id"], status, new_s)])


class FTS5OnlySystem:
    """Baseline: SQLite FTS5 keyword search only."""
    name = "FTS5Only"

    def __init__(self, tmp_dir: str):
        self.sqlite = SQLiteStore(db_path=f"{tmp_dir}/fts5.db")

    def ingest(self, text: str):
        mid = f"mem_{uuid.uuid4().hex[:12]}"
        self.sqlite.upsert_memory(mid, "bench", text, 0.5, 0.5, "active")

    def recall(self, query: str, top_k: int = 5) -> list[dict]:
        keywords = [w for w in query if len(w.strip()) > 0]
        ids = self.sqlite.fts_search_ids("bench", keywords, n=top_k, min_score=-5.0)
        if not ids:
            return []
        mems = self.sqlite.get_memories_batch(ids)
        return [{"memory_id": m["memory_id"], "text": m["text"], "strength": m["strength"]} for m in mems]


class LetheAgentSystem:
    """Full LetheAgent: dual storage + power-law decay + test effect + FTS5 relevance filtering."""
    name = "LetheAgent"

    def __init__(self, tmp_dir: str):
        self.embedder = BGEEmbedder()
        self.sqlite = SQLiteStore(db_path=f"{tmp_dir}/lethe.db")
        self.chroma = ChromaStore(persist_dir=f"{tmp_dir}/lethe_chroma")
        self.lethe = LetheManager(sqlite=self.sqlite)

    def ingest(self, text: str):
        mid = f"mem_{uuid.uuid4().hex[:12]}"
        emb = self.embedder.embed(text)
        self.sqlite.upsert_memory(mid, "bench", text, 0.5, 0.5, "active")
        self.chroma.upsert(mid, "bench", emb, {"text": text})

    def recall(self, query: str, top_k: int = 5) -> list[dict]:
        emb = self.embedder.embed(query)
        keywords = [w for w in query if len(w.strip()) > 0]

        sem_results = self.chroma.query("bench", emb, n=top_k * 4)
        sem_ids = set(r["memory_id"] for r in sem_results)
        meaningful_kw = [w for w in keywords if len(w) >= 2]
        fts_ids_only = set()
        if meaningful_kw and len(query) >= 3:
            fts_results = self.sqlite.fts_search("bench", meaningful_kw, n=top_k * 3, min_score=-5.0)
            fts_ids_only = set(mid for mid, _ in fts_results) - sem_ids

        all_ids = list(sem_ids | fts_ids_only)
        if not all_ids:
            return []

        mems = self.sqlite.get_memories_batch(all_ids)
        sem_map = {r["memory_id"]: r for r in sem_results}

        for m in mems:
            mid = m["memory_id"]
            sem = sem_map.get(mid, {})
            dist = sem.get("distance", 1.0)
            sem_score = max(0.0, 1.0 - dist)

            if mid in sem_map:
                m["_score"] = sem_score * m["strength"]
            elif mid in fts_ids_only:
                m["_score"] = 0.3 * m["strength"]
            else:
                m["_score"] = 0.0

        mems.sort(key=lambda x: x["_score"], reverse=True)
        top = mems[:top_k]

        for m in top:
            boost = 0.1 * (1.0 / (1.0 + m["access_count"] + 1))
            self.sqlite.record_access(m["memory_id"], strength_boost=boost)

        return [{"memory_id": m["memory_id"], "text": m["text"], "strength": m["strength"]} for m in top]

    def apply_decay(self, days: int):
        now = datetime.utcnow()
        for mem in self.sqlite.get_all_active("bench"):
            elapsed = (now - datetime.fromisoformat(mem["last_accessed_at"])).days + days
            new_s = mem["importance"] / (1 + mem["decay_rate"] * elapsed) ** mem["decay_alpha"]
            new_s = max(0.01, min(1.0, new_s))
            status = "archived" if new_s < 0.05 and not mem["is_pinned"] else "active"
            self.sqlite.batch_update_status([(mem["memory_id"], status, new_s)])


ALL_SYSTEMS = [NoMemorySystem, VectorOnlySystem, VectorDecaySystem, FTS5OnlySystem, LetheAgentSystem]
