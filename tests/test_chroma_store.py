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
