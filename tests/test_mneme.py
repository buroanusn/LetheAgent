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
