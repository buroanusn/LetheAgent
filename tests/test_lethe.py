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
