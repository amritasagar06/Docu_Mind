"""Document-level retrieval metrics. Ranked IDs may repeat (several chunks per document)."""
from __future__ import annotations


def recall_at_k(ranked_ids: list[str], expected: set[str], k: int) -> float:
    if not expected:
        raise ValueError("expected cannot be empty")
    return len(set(ranked_ids[:k]) & expected) / len(expected)


def reciprocal_rank_at_k(ranked_ids: list[str], expected: set[str], k: int = 10) -> float:
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0
