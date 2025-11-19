"""Diversity- and fairness-aware reranking methods."""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np


def mmr_rerank(
    candidate_items: Sequence[int],
    relevance_scores: Sequence[float],
    item_embeddings: np.ndarray,
    *,
    lambda_diversity: float = 0.5,
    top_k: int = 10,
) -> List[int]:
    """Apply Maximal Marginal Relevance to rerank candidates."""
    if not candidate_items:
        return []

    selected: List[int] = []
    remaining = list(range(len(candidate_items)))

    while remaining and len(selected) < top_k:
        mmr_scores: List[Tuple[int, float]] = []
        for idx in remaining:
            relevance = relevance_scores[idx]
            diversity = 0.0
            if selected:
                sim = np.dot(item_embeddings[idx], item_embeddings[selected].T)
                diversity = np.max(sim)
            score = (1 - lambda_diversity) * relevance - lambda_diversity * diversity
            mmr_scores.append((idx, score))
        best_idx = max(mmr_scores, key=lambda kv: kv[1])[0]
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [candidate_items[idx] for idx in selected]
