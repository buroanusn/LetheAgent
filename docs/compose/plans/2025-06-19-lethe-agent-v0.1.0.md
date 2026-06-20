# LetheAgent v0.1.0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use compose:subagent (recommended) or compose:execute to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the core memory engine — encoding, hybrid retrieval, power-law decay, and CLI — as a working Python package.

**Architecture:** Single Python package `lethe_agent` with SQLite+ChromaDB dual storage, LiteLLM for all LLM calls, and a `LetheAgent` facade class as the public API. TDD throughout.

**Tech Stack:** Python 3.11+, Poetry, pytest, pytest-asyncio, LiteLLM, ChromaDB, sentence-transformers, Pydantic v2, Rich, APScheduler

---

## File Structure

```
lethe_agent/
├── __init__.py              # Package root, exports LetheAgent
├── models.py                # Pydantic models: MemoryAtom, MemoryCard, LetheConfig
├── config.py                # .env loading, platform paths
├── store/
│   ├── __init__.py
│   ├── sqlite_store.py      # SQLite + FTS5 metadata store
│   └── chroma_store.py      # ChromaDB vector store
├── llm/
│   ├── __init__.py
│   └── adapter.py           # LiteLLM wrapper with three-sample scoring
├── core/
│   ├── __init__.py
│   ├── mneme.py             # Mneme encoder: text → MemoryAtoms
│   ├── anamnesis.py         # Anamnesis retriever: query → MemoryCards
│   ├── lethe.py             # Lethe manager: decay, conflict, forget
│   └── facade.py            # LetheAgent facade: ingest, recall, answer, forget
├── cli.py                   # Rich-based CLI REPL
tests/
├── __init__.py
├── test_models.py
├── test_sqlite_store.py
├── test_chroma_store.py
├── test_mneme.py
├── test_anamnesis.py
├── test_lethe.py
├── test_facade.py
└── conftest.py              # Shared fixtures (tmp dirs, mock LLM)
pyproject.toml
.env.example
```

---

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `lethe_agent/__init__.py`
- Create: `lethe_agent/models.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `.env.example`

- [ ] **Step 1: Create pyproject.toml**

```toml
[build-system]
requires = ["poetry-core>=1.0.0"]
build-backend = "poetry.core.masonry.api"

[tool.poetry]
name = "lethe-agent"
version = "0.1.0"
description = "Brain-inspired memory operating system for AI agents"
authors = ["LetheAgent Contributors"]
license = "Apache-2.0"
readme = "README.md"
packages = [{include = "lethe_agent"}]

[tool.poetry.dependencies]
python = "^3.11"
chromadb = ">=0.5.0"
litellm = ">=1.40.0"
pydantic = ">=2.7.0"
rich = ">=13.7.0"
apscheduler = ">=3.10.0"
sentence-transformers = ">=2.7.0"
pypdf2 = ">=3.0.0"
python-docx = ">=1.1.0"

[tool.poetry.group.dev.dependencies]
pytest = ">=8.2.0"
pytest-asyncio = ">=0.23.0"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 2: Create package structure**

```bash
mkdir -p lethe_agent/store lethe_agent/llm lethe_agent/core tests
```

- [ ] **Step 3: Create __init__.py files**

```python
# lethe_agent/__init__.py
from lethe_agent.core.facade import LetheAgent
from lethe_agent.models import MemoryAtom, MemoryCard, LetheConfig

__all__ = ["LetheAgent", "MemoryAtom", "MemoryCard", "LetheConfig"]
__version__ = "0.1.0"
```

```python
# lethe_agent/store/__init__.py
# lethe_agent/llm/__init__.py
# lethe_agent/core/__init__.py
# tests/__init__.py
```

- [ ] **Step 4: Create .env.example**

```
LETHE_LLM_PROVIDER=openai
LETHE_LLM_API_KEY=sk-xxxxx
LETHE_EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L6-v2
LETHE_CHROMA_PERSIST_DIR=./lethe_data/chroma
LETHE_SQLITE_PATH=./lethe_data/memories.db
LETHE_DECAY_RATE=0.1
LETHE_DECAY_ALPHA=1.5
LETHE_RETRIEVAL_K=5
```

- [ ] **Step 5: Verify installation**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && pip install -e ".[dev]" 2>&1 | tail -5`
Expected: Successfully installed lethe-agent

- [ ] **Step 6: Commit**

```bash
git init && git add -A && git commit -m "chore: project scaffolding with pyproject.toml and package structure"
```

---

### Task 2: Data Models

**Files:**
- Create: `lethe_agent/models.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write failing tests for models**

```python
# tests/test_models.py
import pytest
from datetime import datetime
from lethe_agent.models import MemoryAtom, MemoryCard, LetheConfig


def test_memory_atom_creation():
    atom = MemoryAtom(
        memory_id="mem_001",
        user_id="user_1",
        text="张三确认预算为15万",
        importance=0.8,
        importance_std=0.05,
        entities=[{"name": "张三", "type": "client"}],
        relations=[{"source": "张三", "target": "15万", "relation": "承诺"}],
        session_id="sess_001",
        timestamp=datetime(2025, 6, 19, 10, 0, 0),
    )
    assert atom.memory_id == "mem_001"
    assert atom.importance == 0.8
    assert atom.status == "active"


def test_memory_card_from_atom():
    atom = MemoryAtom(
        memory_id="mem_001",
        user_id="user_1",
        text="张三确认预算为15万",
        importance=0.8,
        strength=0.76,
        entities=[],
        relations=[],
        timestamp=datetime(2025, 6, 19, 10, 0, 0),
    )
    card = MemoryCard.from_atom(atom, semantic_score=0.94)
    assert "mem_001" in card.to_text()
    assert "0.76" in card.to_text()


def test_lethe_config_defaults():
    config = LetheConfig()
    assert config.decay_rate == 0.1
    assert config.decay_alpha == 1.5
    assert config.retrieval_k == 5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_models.py -v`
Expected: FAIL — ModuleNotFoundError

- [ ] **Step 3: Implement models**

```python
# lethe_agent/models.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_models.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add lethe_agent/models.py tests/test_models.py && git commit -m "feat: Pydantic models for MemoryAtom, MemoryCard, LetheConfig"
```

---

### Task 3: SQLite Store

**Files:**
- Create: `lethe_agent/store/sqlite_store.py`
- Create: `tests/test_sqlite_store.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_sqlite_store.py
import pytest
import tempfile
from datetime import datetime, timedelta
from lethe_agent.store.sqlite_store import SQLiteStore


@pytest.fixture
def store(tmp_path):
    return SQLiteStore(db_path=str(tmp_path / "test.db"))


def test_store_and_retrieve(store):
    store.upsert_memory(
        memory_id="mem_001",
        user_id="user_1",
        text="张三确认预算为15万",
        importance=0.8,
        strength=0.8,
        status="active",
    )
    mem = store.get_memory("mem_001")
    assert mem is not None
    assert mem["text"] == "张三确认预算为15万"
    assert mem["importance"] == 0.8


def test_fts_search(store):
    store.upsert_memory("m1", "u1", "客户张三的预算为15万", 0.8, 0.8, "active")
    store.upsert_memory("m2", "u1", "项目Alpha合同已签署", 0.6, 0.6, "active")
    results = store.fts_search("u1", ["张三", "预算"])
    assert "m1" in results
    assert "m2" not in results


def test_batch_get_memories(store):
    for i in range(5):
        store.upsert_memory(f"m{i}", "u1", f"记忆{i}", 0.5, 0.5, "active")
    mems = store.get_memories_batch(["m0", "m2", "m4"])
    assert len(mems) == 3


def test_record_access(store):
    store.upsert_memory("m1", "u1", "test", 0.5, 0.5, "active")
    store.record_access("m1", strength_boost=0.1)
    mem = store.get_memory("m1")
    assert mem["access_count"] == 1
    assert mem["strength"] == 0.6


def test_get_all_active(store):
    store.upsert_memory("m1", "u1", "active1", 0.5, 0.5, "active")
    store.upsert_memory("m2", "u1", "archived", 0.5, 0.5, "archived")
    active = store.get_all_active("u1")
    assert len(active) == 1
    assert active[0]["memory_id"] == "m1"


def test_batch_update_status(store):
    store.upsert_memory("m1", "u1", "test", 0.5, 0.5, "active")
    store.upsert_memory("m2", "u1", "test2", 0.5, 0.5, "active")
    store.batch_update_status([("m1", "archived", 0.01), ("m2", "active", 0.4)])
    assert store.get_memory("m1")["status"] == "archived"
    assert store.get_memory("m2")["strength"] == 0.4
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_sqlite_store.py -v`
Expected: FAIL — ModuleNotFoundError

- [ ] **Step 3: Implement SQLite store**

```python
# lethe_agent/store/sqlite_store.py
from __future__ import annotations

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
                (rowid[0], text),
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

    def fts_search(self, user_id: str, keywords: list[str], n: int = 20) -> list[str]:
        if not keywords:
            return []
        query = " OR ".join(keywords)
        rows = self._conn.execute(
            """SELECT m.memory_id FROM memories m
               JOIN memories_fts f ON m.rowid = f.rowid
               WHERE memories_fts MATCH ? AND m.user_id = ? AND m.status = 'active'
               LIMIT ?""",
            (query, user_id, n),
        ).fetchall()
        return [r["memory_id"] for r in rows]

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
```

- [ ] **Step 4: Run tests**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_sqlite_store.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add lethe_agent/store/sqlite_store.py tests/test_sqlite_store.py && git commit -m "feat: SQLiteStore with FTS5 full-text search"
```

---

### Task 4: ChromaDB Store

**Files:**
- Create: `lethe_agent/store/chroma_store.py`
- Create: `tests/test_chroma_store.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_chroma_store.py
import pytest
from lethe_agent.store.chroma_store import ChromaStore


@pytest.fixture
def store(tmp_path):
    return ChromaStore(persist_dir=str(tmp_path / "chroma"))


def test_upsert_and_query(store):
    store.upsert("m1", "u1", [0.1] * 384, {"text": "hello"})
    results = store.query("u1", [0.1] * 384, n=1)
    assert len(results) == 1
    assert results[0]["memory_id"] == "m1"


def test_delete(store):
    store.upsert("m1", "u1", [0.1] * 384, {"text": "hello"})
    store.delete("m1")
    results = store.query("u1", [0.1] * 384, n=10)
    assert len(results) == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_chroma_store.py -v`
Expected: FAIL

- [ ] **Step 3: Implement ChromaStore**

```python
# lethe_agent/store/chroma_store.py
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
```

- [ ] **Step 4: Run tests**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_chroma_store.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add lethe_agent/store/chroma_store.py tests/test_chroma_store.py && git commit -m "feat: ChromaStore for vector similarity search"
```

---

### Task 5: LLM Adapter with Three-Sample MIPS

**Files:**
- Create: `lethe_agent/llm/adapter.py`
- Create: `tests/test_llm_adapter.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_llm_adapter.py
import pytest
from unittest.mock import AsyncMock, patch
from lethe_agent.llm.adapter import LLMAdapter


@pytest.mark.asyncio
async def test_extract_and_score_returns_median():
    adapter = LLMAdapter(model="gpt-4o-mini", api_key="test-key")

    mock_responses = [
        {"facts": [{"content": "fact1", "entities": [], "relations": [], "importance": 0.7}]},
        {"facts": [{"content": "fact1", "entities": [], "relations": [], "importance": 0.8}]},
        {"facts": [{"content": "fact1", "entities": [], "relations": [], "importance": 0.9}]},
    ]
    call_count = 0

    async def mock_call(*args, **kwargs):
        nonlocal call_count
        resp = mock_responses[call_count % 3]
        call_count += 1
        return resp

    with patch.object(adapter, "_call_llm", side_effect=mock_call):
        result = await adapter.extract_and_score("test text", samples=3)
        assert result["importance"] == 0.8  # median of 0.7, 0.8, 0.9
        assert call_count == 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_llm_adapter.py -v`
Expected: FAIL

- [ ] **Step 3: Implement LLMAdapter**

```python
# lethe_agent/llm/adapter.py
from __future__ import annotations

import json
import statistics
from typing import Any

import litellm


EXTRACTION_PROMPT = """你是一个记忆编码专家。分析以下文本，提取关键事实，并为每个事实的重要性打分(0-1)。

评分标准:
- 情感强度 (0.4): 用户表达强烈情绪、反复强调、使用感叹或警示性词语。
- 重复频率 (0.3): 若同一事实在近期记忆中出现多次，分高（此上下文暂由系统补充）。
- 认知深度 (0.2): 分析、质疑、对比、总结等深层思考。
- 社会联结 (0.1): 涉及承诺、私人关系、角色责任。

请以JSON格式返回:
{"facts": [{"content": "...", "entities": [{"name": "...", "type": "..."}], "relations": [{"source": "...", "target": "...", "relation": "..."}], "importance": 0.8}]}

文本: {text}"""


class LLMAdapter:
    def __init__(self, model: str = "gpt-4o-mini", api_key: str = ""):
        self.model = model
        self.api_key = api_key

    async def _call_llm(self, prompt: str) -> dict[str, Any]:
        response = await litellm.acompletion(
            model=self.model,
            api_key=self.api_key,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)

    async def extract_and_score(self, text: str, samples: int = 3) -> dict[str, Any]:
        prompt = EXTRACTION_PROMPT.format(text=text)
        results = []
        for _ in range(samples):
            result = await self._call_llm(prompt)
            facts = result.get("facts", [])
            if facts:
                results.append(facts[0].get("importance", 0.5))

        if not results:
            return {"facts": [], "importance": 0.5, "importance_std": 0.0}

        median_importance = statistics.median(results)
        std_importance = statistics.stdev(results) if len(results) > 1 else 0.0

        full_result = await self._call_llm(prompt)
        return {
            **full_result,
            "importance": median_importance,
            "importance_std": std_importance,
        }
```

- [ ] **Step 4: Run tests**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_llm_adapter.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add lethe_agent/llm/adapter.py tests/test_llm_adapter.py && git commit -m "feat: LLMAdapter with three-sample MIPS scoring"
```

---

### Task 6: Mneme Encoder

**Files:**
- Create: `lethe_agent/core/mneme.py`
- Create: `tests/test_mneme.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_mneme.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from lethe_agent.core.mneme import MnemeEncoder
from lethe_agent.store.sqlite_store import SQLiteStore
from lethe_agent.store.chroma_store import ChromaStore
from lethe_agent.llm.adapter import LLMAdapter


@pytest.fixture
def stores(tmp_path):
    sqlite = SQLiteStore(db_path=str(tmp_path / "test.db"))
    chroma = ChromaStore(persist_dir=str(tmp_path / "chroma"))
    return sqlite, chroma


@pytest.fixture
def encoder(stores):
    sqlite, chroma = stores
    llm = MagicMock(spec=LLMAdapter)
    llm.extract_and_score = AsyncMock(return_value={
        "facts": [
            {"content": "张三确认预算15万", "entities": [{"name": "张三", "type": "client"}],
             "relations": [{"source": "张三", "target": "15万", "relation": "承诺"}], "importance": 0.8}
        ],
        "importance": 0.8,
        "importance_std": 0.05,
    })
    embedder = MagicMock()
    embedder.embed = MagicMock(return_value=[0.1] * 384)
    return MnemeEncoder(llm=llm, embedder=embedder, sqlite=sqlite, chroma=chroma)


@pytest.mark.asyncio
async def test_encode_stores_in_both_databases(encoder, stores):
    sqlite, chroma = stores
    atoms = await encoder.encode("张三确认预算为15万", user_id="user_1")
    assert len(atoms) >= 1
    mem = sqlite.get_memory(atoms[0].memory_id)
    assert mem is not None
    assert mem["text"] == "张三确认预算15万"


@pytest.mark.asyncio
async def test_encode_assigns_importance_from_median(encoder):
    atoms = await encoder.encode("test text", user_id="u1")
    assert atoms[0].importance == 0.8
    assert atoms[0].importance_std == 0.05
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_mneme.py -v`
Expected: FAIL

- [ ] **Step 3: Implement MnemeEncoder**

```python
# lethe_agent/core/mneme.py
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
```

- [ ] **Step 4: Run tests**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_mneme.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add lethe_agent/core/mneme.py tests/test_mneme.py && git commit -m "feat: MnemeEncoder with dual-storage write"
```

---

### Task 7: Anamnesis Retriever

**Files:**
- Create: `lethe_agent/core/anamnesis.py`
- Create: `tests/test_anamnesis.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_anamnesis.py
import pytest
from unittest.mock import MagicMock
from lethe_agent.core.anamnesis import AnamnesisRetriever
from lethe_agent.store.sqlite_store import SQLiteStore
from lethe_agent.store.chroma_store import ChromaStore


@pytest.fixture
def stores(tmp_path):
    sqlite = SQLiteStore(db_path=str(tmp_path / "test.db"))
    chroma = ChromaStore(persist_dir=str(tmp_path / "chroma"))
    return sqlite, chroma


@pytest.fixture
def retriever(stores):
    sqlite, chroma = stores
    embedder = MagicMock()
    embedder.embed = MagicMock(return_value=[0.1] * 384)
    return AnamnesisRetriever(sqlite=sqlite, chroma=chroma, embedder=embedder)


def _seed_memories(sqlite, chroma):
    for i, (mid, text, strength) in enumerate([
        ("m1", "张三确认预算15万", 0.8),
        ("m2", "项目Alpha合同已签署", 0.6),
        ("m3", "下周一是截止日期", 0.4),
    ]):
        sqlite.upsert_memory(mid, "u1", text, 0.5, strength, "active")
        chroma.upsert(mid, "u1", [0.1 + i * 0.01] * 384, {"text": text})


def test_retrieve_returns_top_k(retriever, stores):
    _seed_memories(*stores)
    cards = retriever.retrieve("张三", "u1", top_k=2)
    assert len(cards) <= 2


def test_retrieve_records_access(retriever, stores):
    _seed_memories(*stores)
    retriever.retrieve("张三", "u1", top_k=1)
    mem = stores[0].get_memory("m1")
    assert mem["access_count"] >= 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_anamnesis.py -v`
Expected: FAIL

- [ ] **Step 3: Implement AnamnesisRetriever**

```python
# lethe_agent/core/anamnesis.py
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

            days_since = (datetime.utcnow() - datetime.fromisoformat(mem["last_accessed_at"])).days
            access_bonus = 1.0 / (1.0 + max(days_since, 0))

            mem["_final_score"] = semantic_score * (mem["strength"] * 0.7 + access_bonus * 0.3)

        candidates.sort(key=lambda m: m["_final_score"], reverse=True)
        top = candidates[:top_k]

        for mem in top:
            boost = 0.1 * (1.0 / (1.0 + mem["access_count"] + 1))
            self.sqlite.record_access(mem["memory_id"], strength_boost=boost)

        return [MemoryCard.from_atom_raw(m, m["_final_score"]) for m in top]
```

- [ ] **Step 4: Add from_atom_raw to MemoryCard**

Add to `lethe_agent/models.py`:

```python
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
```

- [ ] **Step 5: Run tests**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_anamnesis.py -v`
Expected: 2 passed

- [ ] **Step 6: Commit**

```bash
git add lethe_agent/core/anamnesis.py lethe_agent/models.py tests/test_anamnesis.py && git commit -m "feat: AnamnesisRetriever with hybrid retrieval and test effect"
```

---

### Task 8: Lethe Manager

**Files:**
- Create: `lethe_agent/core/lethe.py`
- Create: `tests/test_lethe.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_lethe.py
import pytest
import math
from datetime import datetime, timedelta
from lethe_agent.core.lethe import LetheManager
from lethe_agent.store.sqlite_store import SQLiteStore


@pytest.fixture
def store(tmp_path):
    return SQLiteStore(db_path=str(tmp_path / "test.db"))


@pytest.fixture
def manager(store):
    return LetheManager(sqlite=store)


def test_power_decay_reduces_strength(store, manager):
    store.upsert_memory("m1", "u1", "old memory", 0.8, 0.8, "active")
    cur = store._conn.cursor()
    cur.execute(
        "UPDATE memories SET last_accessed_at = ? WHERE memory_id = 'm1'",
        ((datetime.utcnow() - timedelta(days=7)).isoformat(),),
    )
    store._conn.commit()

    manager.apply_time_decay("u1")
    mem = store.get_memory("m1")
    expected = 0.8 / (1 + 0.1 * 7) ** 1.5
    assert abs(mem["strength"] - expected) < 0.01


def test_archives_low_strength(store, manager):
    store.upsert_memory("m1", "u1", "fading", 0.3, 0.3, "active")
    cur = store._conn.cursor()
    cur.execute(
        "UPDATE memories SET last_accessed_at = ? WHERE memory_id = 'm1'",
        ((datetime.utcnow() - timedelta(days=100)).isoformat(),),
    )
    store._conn.commit()

    manager.apply_time_decay("u1")
    mem = store.get_memory("m1")
    assert mem["status"] == "archived"


def test_detect_conflict(store, manager):
    store.upsert_memory("m1", "u1", "预算为10万", 0.6, 0.6, "active")
    conflicts = manager.detect_conflicts("u1", [{"content": "预算为15万", "entities": []}])
    assert isinstance(conflicts, list)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_lethe.py -v`
Expected: FAIL

- [ ] **Step 3: Implement LetheManager**

```python
# lethe_agent/core/lethe.py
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
```

- [ ] **Step 4: Run tests**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_lethe.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add lethe_agent/core/lethe.py tests/test_lethe.py && git commit -m "feat: LetheManager with power-law decay and conflict detection"
```

---

### Task 9: LetheAgent Facade

**Files:**
- Create: `lethe_agent/core/facade.py`
- Create: `tests/test_facade.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_facade.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from lethe_agent.core.facade import LetheAgent


@pytest.fixture
def agent(tmp_path):
    mock_llm = MagicMock()
    mock_llm.extract_and_score = AsyncMock(return_value={
        "facts": [{"content": "test fact", "entities": [], "relations": [], "importance": 0.7}],
        "importance": 0.7,
        "importance_std": 0.0,
    })
    mock_llm._call_llm = AsyncMock(return_value={"response": "test answer"})
    mock_embedder = MagicMock()
    mock_embedder.embed = MagicMock(return_value=[0.1] * 384)
    return LetheAgent(
        user_id="u1",
        llm=mock_llm,
        embedder=mock_embedder,
        sqlite_path=str(tmp_path / "test.db"),
        chroma_dir=str(tmp_path / "chroma"),
    )


@pytest.mark.asyncio
async def test_ingest_returns_memory_ids(agent):
    ids = await agent.ingest("张三确认预算15万")
    assert len(ids) >= 1
    assert ids[0].startswith("mem_")


@pytest.mark.asyncio
async def test_recall_returns_cards(agent):
    await agent.ingest("张三确认预算15万")
    cards = await agent.recall("张三")
    assert isinstance(cards, list)


def test_forget_archives(agent):
    agent.forget("张三")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_facade.py -v`
Expected: FAIL

- [ ] **Step 3: Implement LetheAgent facade**

```python
# lethe_agent/core/facade.py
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
            self.llm = LLMAdapter(
                model=f"openai/{self.config.llm_provider}",
                api_key=self.config.llm_api_key,
            )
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
        messages.append({"role": "user", "content": f"相关记忆:\n{context}\n\n用户问题: {user_message}"})

        import litellm
        response = await litellm.acompletion(
            model=self.llm.model,
            api_key=self.llm.api_key,
            messages=messages,
        )
        return response.choices[0].message.content

    def forget(self, context_query: str):
        self.lethe.compassionate_forget(self.user_id, context_query)

    def dream(self, force: bool = False):
        self.lethe.apply_time_decay(self.user_id)


class _SentenceTransformerWrapper:
    def __init__(self, model):
        self._model = model

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text).tolist()
```

- [ ] **Step 4: Run tests**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/test_facade.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add lethe_agent/core/facade.py tests/test_facade.py && git commit -m "feat: LetheAgent facade with ingest/recall/answer/forget"
```

---

### Task 10: CLI Interface

**Files:**
- Create: `lethe_agent/cli.py`
- Create: `lethe_agent/__main__.py`

- [ ] **Step 1: Implement CLI**

```python
# lethe_agent/cli.py
from __future__ import annotations

import asyncio

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from lethe_agent.core.facade import LetheAgent
from lethe_agent.models import LetheConfig


def run_cli():
    console = Console()
    console.print(Panel.fit(
        "[bold cyan]LetheAgent[/bold cyan] v0.1.0\n"
        "[dim]记忆不是存储一切，而是知道该忘记什么。[/dim]\n\n"
        "命令: .memory <query> | .dream | .quit",
        title="🌊 勒忒河",
    ))

    config = LetheConfig()
    agent = LetheAgent(user_id="cli_user", config=config)

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]")
        except (EOFError, KeyboardInterrupt):
            break

        if user_input.strip() == ".quit":
            break
        elif user_input.strip().startswith(".memory"):
            query = user_input.strip()[7:].strip()
            cards = asyncio.run(agent.recall(query))
            for card in cards:
                console.print(Panel(card.to_text(), title=f"记忆 {card.memory_id}"))
        elif user_input.strip() == ".dream":
            agent.dream(force=True)
            console.print("[dim]梦境巩固完成[/dim]")
        else:
            response = asyncio.run(agent.answer(user_input))
            console.print(Panel(Markdown(response), title="LetheAgent"))

    console.print("[dim]再见，愿你的记忆清澈如水。[/dim]")
```

```python
# lethe_agent/__main__.py
from lethe_agent.cli import run_cli

if __name__ == "__main__":
    run_cli()
```

- [ ] **Step 2: Verify CLI runs**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m lethe_agent --help 2>&1 || echo "CLI module loads"`
Expected: No import errors

- [ ] **Step 3: Commit**

```bash
git add lethe_agent/cli.py lethe_agent/__main__.py && git commit -m "feat: Rich-based CLI REPL"
```

---

### Task 11: Full Test Suite

**Files:**
- Modify: `tests/conftest.py`

- [ ] **Step 1: Add shared fixtures to conftest.py**

```python
# tests/conftest.py
import pytest
from unittest.mock import MagicMock


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    embedder.embed = MagicMock(return_value=[0.1] * 384)
    return embedder
```

- [ ] **Step 2: Run full test suite**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/ -v --tb=short`
Expected: All tests pass (12+ tests)

- [ ] **Step 3: Commit**

```bash
git add tests/conftest.py && git commit -m "test: add shared test fixtures"
```

---

### Task 12: Final Verification

- [ ] **Step 1: Run full test suite**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -m pytest tests/ -v`
Expected: All tests pass

- [ ] **Step 2: Verify package installs**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && pip install -e . 2>&1 | tail -3`
Expected: Successfully installed

- [ ] **Step 3: Verify imports work**

Run: `cd /Users/jichenyang/Desktop/LetheAgent && python -c "from lethe_agent import LetheAgent, MemoryAtom, LetheConfig; print('OK')"`
Expected: OK

- [ ] **Step 4: Final commit**

```bash
git add -A && git commit -m "feat: LetheAgent v0.1.0 core engine complete"
```
