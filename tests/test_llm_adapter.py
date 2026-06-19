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
