from __future__ import annotations

import chromadb


class ChromaStore:
    def __init__(self, persist_dir: str = "./lethe_data/chroma"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name="memories",
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, memory_id: str, user_id: str, embedding: list[float], metadata: dict):
        meta = {**metadata, "user_id": user_id}
        self._collection.upsert(
            ids=[memory_id],
            embeddings=[embedding],
            metadatas=[meta],
        )

    def query(self, user_id: str, embedding: list[float], n: int = 50) -> list[dict]:
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=n,
            where={"user_id": user_id},
        )
        output = []
        if results["ids"] and results["ids"][0]:
            for i, mid in enumerate(results["ids"][0]):
                output.append({
                    "memory_id": mid,
                    "distance": results["distances"][0][i] if results["distances"] else 0,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                })
        return output

    def delete(self, memory_id: str):
        self._collection.delete(ids=[memory_id])
