"""Ranking metric implementations."""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple, Sequence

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


def hit_rate_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    return 1.0 if any(item in relevant for item in recommended[:k]) else 0.0


def mrr_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    for idx, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            return 1.0 / idx
    return 0.0


def map_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for idx, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            precision_sum += hits / idx
    return precision_sum / min(len(relevant), k)


def r_precision(recommended: List[int], relevant: set[int]) -> float:
    if not relevant:
        return 0.0
    top_r = recommended[: len(relevant)]
    hits = sum(1 for item in top_r if item in relevant)
    return hits / len(relevant)


def coverage_at_k(recommendations: Dict[int, List[int]], k: int, catalog_size: int) -> float:
    unique_items = {item for recs in recommendations.values() for item in recs[:k]}
    if catalog_size == 0:
        return 0.0
    return len(unique_items) / catalog_size


def gini_index(exposures: Dict[int, int]) -> float:
    values = np.array(list(exposures.values()), dtype=float)
    if values.size == 0 or np.all(values == 0):
        return 0.0
    values.sort()
    n = len(values)
    cumulative = np.cumsum(values)
    return (n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n


def compute_ranking_metrics(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set[int]],
    ks: Iterable[int] = (10,),
    *,
    catalog_size: int | None = None,
    item_embeddings: Dict[int, np.ndarray] | None = None,
    popularity: Dict[int, int] | None = None,
    tail_popularity_threshold: int | None = None,
) -> Dict[str, float]:
    results: Dict[str, List[float]] = {}
    tail_hits: Dict[int, List[float]] = {}
    for user, recs in recommendations.items():
        relevant = ground_truth.get(user, set())
        for k in ks:
            results.setdefault(f"recall@{k}", []).append(recall_at_k(recs, relevant, k))
            results.setdefault(f"ndcg@{k}", []).append(ndcg_at_k(recs, relevant, k))
            results.setdefault(f"hitrate@{k}", []).append(hit_rate_at_k(recs, relevant, k))
            results.setdefault(f"mrr@{k}", []).append(mrr_at_k(recs, relevant, k))
            results.setdefault(f"map@{k}", []).append(map_at_k(recs, relevant, k))
            if tail_popularity_threshold is not None and popularity is not None:
                tail_recs = [item for item in recs[:k] if popularity.get(item, 0) <= tail_popularity_threshold]
                tail_hits.setdefault(f"tail_hitrate@{k}", []).append(hit_rate_at_k(tail_recs, relevant, k))
        results.setdefault("r_precision", []).append(r_precision(recs, relevant))

    metrics = {metric: float(np.mean(values)) for metric, values in results.items() if values}
    metrics.update({metric: float(np.mean(values)) for metric, values in tail_hits.items() if values})

    if catalog_size:
        for k in ks:
            metrics[f"coverage@{k}"] = coverage_at_k(recommendations, k, catalog_size)

    if popularity:
        exposures: Dict[int, int] = {}
        for recs in recommendations.values():
            for item in recs:
                exposures[item] = exposures.get(item, 0) + 1
        metrics["gini_index"] = gini_index(exposures)

    if item_embeddings:
        for k in ks:
            divs = []
            for recs in recommendations.values():
                vecs = [item_embeddings[item] for item in recs[:k] if item in item_embeddings]
                if len(vecs) < 2:
                    continue
                vecs = np.array(vecs)
                sims = np.dot(vecs, vecs.T)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms[norms == 0] = 1
                cosine = sims / (norms * norms.T + 1e-8)
                triu = cosine[np.triu_indices_from(cosine, k=1)]
                if triu.size > 0:
                    divs.append(1 - np.mean(triu))
            if divs:
                metrics[f"intra_diversity@{k}"] = float(np.mean(divs))

    return metrics
