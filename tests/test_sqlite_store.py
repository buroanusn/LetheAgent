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
    result_ids = [mid for mid, _ in results]
    assert "m1" in result_ids
    assert "m2" not in result_ids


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
