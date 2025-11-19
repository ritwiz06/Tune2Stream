"""Item-based KNN recommender."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class ItemKNNSimilarity:
    """Compute cosine item-item similarity using implicit feedback."""

    def __init__(self, k_neighbors: int = 100):
        self.k_neighbors = k_neighbors
        self._item_index: Dict[int, int] = {}
        self._similarity: np.ndarray | None = None

    def fit(
        self,
        interactions: pd.DataFrame,
        *,
        user_col: str = "user_id",
        item_col: str = "movie_id",
    ) -> "ItemKNNSimilarity":
        if interactions.empty:
            self._similarity = None
            self._item_index = {}
            return self

        pivot = (
            interactions.assign(value=1.0)
            .pivot_table(index=user_col, columns=item_col, values="value", fill_value=0.0)
        )
        item_ids = pivot.columns.to_list()
        self._item_index = {int(item_id): idx for idx, item_id in enumerate(item_ids)}
        matrix = pivot.to_numpy(dtype=np.float32)
        self._similarity = cosine_similarity(matrix.T)
        return self

    def recommend(self, user_history: Dict[int, Sequence[int]], k: int = 10) -> Dict[int, List[int]]:
        if self._similarity is None:
            return {user: [] for user in user_history}

        results: Dict[int, List[int]] = {}
        for user, items in user_history.items():
            candidates: Dict[int, float] = {}
            for item in items:
                idx = self._item_index.get(int(item))
                if idx is None:
                    continue
                sims = self._similarity[idx]
                for target_idx, score in enumerate(sims):
                    target_item = list(self._item_index.keys())[target_idx]
                    if target_item in items:
                        continue
                    candidates[target_item] = candidates.get(target_item, 0.0) + float(score)

            ranked = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
            results[int(user)] = [item for item, _ in ranked[:k]]
        return results
