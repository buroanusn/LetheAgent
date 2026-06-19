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
