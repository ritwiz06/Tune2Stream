"""Ranking metric implementations."""
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np


def recall_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for idx, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg


def compute_ranking_metrics(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set[int]],
    ks: Iterable[int] = (10,),
) -> Dict[str, float]:
    results: Dict[str, List[float]] = {}
    for user, recs in recommendations.items():
        relevant = ground_truth.get(user, set())
        for k in ks:
            results.setdefault(f"recall@{k}", []).append(recall_at_k(recs, relevant, k))
            results.setdefault(f"ndcg@{k}", []).append(ndcg_at_k(recs, relevant, k))
    return {metric: float(np.mean(values)) for metric, values in results.items() if values}
