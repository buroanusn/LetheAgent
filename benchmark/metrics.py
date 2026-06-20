"""Evaluation metrics for memory benchmark."""
from __future__ import annotations


def recall_at_k(retrieved: list[dict], expected_keywords: list[str], k: int = 5) -> float:
    """前K条检索结果中包含期望关键词的比例。"""
    top_k = retrieved[:k]
    texts = " ".join(r.get("text", "") for r in top_k)
    hits = sum(1 for kw in expected_keywords if kw in texts)
    return hits / len(expected_keywords) if expected_keywords else 0.0


def precision_at_k(retrieved: list[dict], expected_keywords: list[str], k: int = 5) -> float:
    """前K条检索结果中相关记忆的比例。"""
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    texts = " ".join(r.get("text", "") for r in top_k)
    hits = sum(1 for kw in expected_keywords if kw in texts)
    return hits / len(top_k)


def mrr(retrieved: list[dict], expected_keywords: list[str]) -> float:
    """正确答案的平均排名倒数。"""
    for i, r in enumerate(retrieved):
        text = r.get("text", "")
        if any(kw in text for kw in expected_keywords):
            return 1.0 / (i + 1)
    return 0.0


def map_score(retrieved: list[dict], expected_keywords: list[str]) -> float:
    """Mean Average Precision。"""
    relevant = 0
    precision_sum = 0.0
    for i, r in enumerate(retrieved):
        text = r.get("text", "")
        if any(kw in text for kw in expected_keywords):
            relevant += 1
            precision_sum += relevant / (i + 1)
    return precision_sum / len(expected_keywords) if expected_keywords else 0.0


def memory_utilization(memories: list[dict]) -> dict:
    """记忆库利用率统计。"""
    if not memories:
        return {"total": 0, "active": 0, "archived": 0, "avg_strength": 0.0}
    active = sum(1 for m in memories if m.get("status") == "active")
    strengths = [m.get("strength", 0) for m in memories]
    return {
        "total": len(memories),
        "active": active,
        "archived": len(memories) - active,
        "avg_strength": sum(strengths) / len(strengths) if strengths else 0.0,
    }


def drift_score(retrieved: list[dict], correct_client: str, correct_value: str) -> float:
    """漂移测试：检索结果是否指向正确的客户/值。"""
    if not retrieved:
        return 0.0
    top_text = retrieved[0].get("text", "")
    if correct_value and correct_value in top_text:
        return 1.0
    if correct_client and correct_client in top_text:
        return 0.5
    return 0.0
