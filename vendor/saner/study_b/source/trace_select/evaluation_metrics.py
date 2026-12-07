from __future__ import annotations

import math
from typing import Iterable, Sequence, Set


def precision_at_k(ranked_ids: Sequence[str], truth_ids: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    window = list(ranked_ids[:k])
    if not window:
        return 0.0
    hits = sum(1 for test_id in window if test_id in truth_ids)
    return hits / len(window)


def recall_at_k(ranked_ids: Sequence[str], truth_ids: Set[str], k: int) -> float:
    if not truth_ids or k <= 0:
        return 0.0
    window = list(ranked_ids[:k])
    hits = sum(1 for test_id in window if test_id in truth_ids)
    return hits / len(truth_ids)


def mean_reciprocal_rank(ranked_ids: Sequence[str], truth_ids: Set[str], k: int | None = None) -> float:
    if not truth_ids:
        return 0.0
    window = list(ranked_ids if k is None else ranked_ids[:k])
    for index, test_id in enumerate(window, start=1):
        if test_id in truth_ids:
            return 1.0 / index
    return 0.0


def _dcg(relevances: Iterable[float]) -> float:
    return sum(rel / math.log2(index + 2) for index, rel in enumerate(relevances))


def ndcg_at_k(ranked_ids: Sequence[str], truth_ids: Set[str], k: int, *, relevance: dict[str, float] | None = None) -> float:
    if k <= 0:
        return 0.0
    rel_lookup = relevance or {test_id: 1.0 for test_id in truth_ids}
    ranked_window = list(ranked_ids[:k])
    observed = [float(rel_lookup.get(test_id, 0.0)) if test_id in truth_ids else 0.0 for test_id in ranked_window]
    ideal = sorted((float(rel_lookup.get(test_id, 1.0)) for test_id in truth_ids), reverse=True)[:k]
    if not ideal:
        return 0.0
    denom = _dcg(ideal)
    if denom <= 0:
        return 0.0
    return _dcg(observed) / denom


