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
