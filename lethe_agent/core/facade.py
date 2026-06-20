from __future__ import annotations

from lethe_agent.core.anamnesis import AnamnesisRetriever
from lethe_agent.core.lethe import LetheManager
from lethe_agent.core.mneme import MnemeEncoder
from lethe_agent.llm.adapter import LLMAdapter
from lethe_agent.models import LetheConfig, MemoryCard
from lethe_agent.store.chroma_store import ChromaStore
from lethe_agent.store.sqlite_store import SQLiteStore


class LetheAgent:
    def __init__(
        self,
        user_id: str,
        config: LetheConfig | None = None,
        llm: LLMAdapter | None = None,
        embedder=None,
        sqlite_path: str = "./lethe_data/memories.db",
        chroma_dir: str = "./lethe_data/chroma",
    ):
        self.user_id = user_id
        self.config = config or LetheConfig()
        self.sqlite = SQLiteStore(db_path=sqlite_path)
        self.chroma = ChromaStore(persist_dir=chroma_dir)

        if llm is None:
            self.llm = LLMAdapter.from_env()
        else:
            self.llm = llm

        if embedder is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.config.embedding_model)
            self.embedder = _SentenceTransformerWrapper(self._model)
        else:
            self.embedder = embedder

        self.encoder = MnemeEncoder(
            llm=self.llm,
            embedder=self.embedder,
            sqlite=self.sqlite,
            chroma=self.chroma,
            mips_samples=self.config.mips_samples,
        )
        self.retriever = AnamnesisRetriever(
            sqlite=self.sqlite,
            chroma=self.chroma,
            embedder=self.embedder,
        )
        self.lethe = LetheManager(sqlite=self.sqlite)

    async def ingest(
        self, content: str, session_id: str | None = None, pin: bool = False
    ) -> list[str]:
        atoms = await self.encoder.encode(content, self.user_id, session_id)
        return [a.memory_id for a in atoms]

    async def recall(self, query: str, top_k: int | None = None) -> list[MemoryCard]:
        k = top_k or self.config.retrieval_k
        return self.retriever.retrieve(query, self.user_id, top_k=k)

    async def answer(self, user_message: str, system_prompt: str | None = None) -> str:
        await self.ingest(user_message)
        cards = await self.recall(user_message)
        context = "\n".join(c.to_text() for c in cards)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        else:
            messages.append({
                "role": "system",
                "content": "你是LetheAgent，一个拥有持久记忆的AI助手。根据提供的记忆上下文回答用户问题。如果记忆中没有相关信息，坦诚说明。",
            })
        messages.append({"role": "user", "content": f"相关记忆:\n{context}\n\n用户问题: {user_message}"})

        return await self.llm.chat(messages)

    def forget(self, context_query: str):
        self.lethe.compassionate_forget(self.user_id, context_query)

    def dream(self, force: bool = False):
        self.lethe.apply_time_decay(self.user_id)


class _SentenceTransformerWrapper:
    def __init__(self, model):
        self._model = model

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text).tolist()
