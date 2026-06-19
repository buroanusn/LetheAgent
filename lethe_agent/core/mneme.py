from __future__ import annotations

import uuid
from datetime import datetime

from lethe_agent.llm.adapter import LLMAdapter
from lethe_agent.models import MemoryAtom
from lethe_agent.store.chroma_store import ChromaStore
from lethe_agent.store.sqlite_store import SQLiteStore


class MnemeEncoder:
    def __init__(
        self,
        llm: LLMAdapter,
        embedder,
        sqlite: SQLiteStore,
        chroma: ChromaStore,
        mips_samples: int = 3,
    ):
        self.llm = llm
        self.embedder = embedder
        self.sqlite = sqlite
        self.chroma = chroma
        self.mips_samples = mips_samples

    async def encode(
        self, text: str, user_id: str, session_id: str | None = None
    ) -> list[MemoryAtom]:
        extracted = await self.llm.extract_and_score(text, samples=self.mips_samples)
        facts = extracted.get("facts", [])

        atoms = []
        for fact in facts:
            memory_id = f"mem_{uuid.uuid4().hex[:12]}"
            embedding = self.embedder.embed(fact["content"])

            atom = MemoryAtom(
                memory_id=memory_id,
                user_id=user_id,
                text=fact["content"],
                embedding=embedding,
                importance=extracted.get("importance", 0.5),
                importance_std=extracted.get("importance_std", 0.0),
                strength=extracted.get("importance", 0.5),
                entities=fact.get("entities", []),
                relations=fact.get("relations", []),
                session_id=session_id,
                timestamp=datetime.utcnow(),
            )

            self.sqlite.upsert_memory(
                memory_id=atom.memory_id,
                user_id=atom.user_id,
                text=atom.text,
                importance=atom.importance,
                strength=atom.strength,
                status="active",
                importance_std=atom.importance_std,
                source_session_id=atom.session_id,
            )

            self.chroma.upsert(
                memory_id=atom.memory_id,
                user_id=atom.user_id,
                embedding=embedding,
                metadata={"text": atom.text},
            )

            atoms.append(atom)

        return atoms
