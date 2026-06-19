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
