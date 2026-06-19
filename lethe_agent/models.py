from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class LetheConfig(BaseModel):
    decay_rate: float = Field(default=0.1, description="幂律衰减速率")
    decay_alpha: float = Field(default=1.5, description="幂律指数")
    retrieval_k: int = Field(default=5, description="检索返回记忆条数")
    mips_samples: int = Field(default=3, description="MIPS评分采样次数")
    embedding_model: str = Field(
        default="paraphrase-multilingual-MiniLM-L6-v2",
        description="嵌入模型名称",
    )
    llm_provider: str = Field(default="openai", description="LLM提供商")
    llm_api_key: str = Field(default="", description="LLM API密钥")
    chroma_persist_dir: str = Field(default="./lethe_data/chroma")
    sqlite_path: str = Field(default="./lethe_data/memories.db")


class MemoryAtom(BaseModel):
    memory_id: str
    user_id: str
    text: str
    embedding: list[float] | None = None
    importance: float = Field(ge=0.0, le=1.0, default=0.5)
    importance_std: float = Field(ge=0.0, default=0.0)
    strength: float = Field(ge=0.0, le=1.0, default=0.5)
    entities: list[dict[str, Any]] = Field(default_factory=list)
    relations: list[dict[str, Any]] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    session_id: str | None = None
    source_doc: str | None = None
    is_pinned: bool = False
    status: str = "active"
    access_count: int = 0
    last_accessed_at: datetime = Field(default_factory=datetime.utcnow)
    decay_rate: float = 0.1
    decay_alpha: float = 1.5


class MemoryCard(BaseModel):
    memory_id: str
    text: str
    strength: float
    semantic_score: float
    entities: list[dict[str, Any]] = Field(default_factory=list)
    source_session: str | None = None
    timestamp: datetime | None = None

    @classmethod
    def from_atom(cls, atom: MemoryAtom, semantic_score: float = 0.0) -> MemoryCard:
        return cls(
            memory_id=atom.memory_id,
            text=atom.text,
            strength=atom.strength,
            semantic_score=semantic_score,
            entities=atom.entities,
            source_session=atom.session_id,
            timestamp=atom.timestamp,
        )

    @classmethod
    def from_atom_raw(cls, row: dict, semantic_score: float = 0.0) -> MemoryCard:
        return cls(
            memory_id=row["memory_id"],
            text=row["text"],
            strength=row["strength"],
            semantic_score=semantic_score,
            entities=[],
            source_session=row.get("source_session_id"),
            timestamp=row.get("created_at"),
        )

    def to_text(self) -> str:
        parts = [
            f"[记忆卡片 | 强度:{self.strength:.2f} | ID:{self.memory_id}]",
            f"内容: {self.text}",
        ]
        if self.source_session:
            parts.append(f"来源: 会话{self.source_session}")
        if self.entities:
            names = ", ".join(e.get("name", "") for e in self.entities)
            parts.append(f"关联实体: {names}")
        return "\n".join(parts)
