"""Popularity-based recommender."""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence

import pandas as pd


class PopularityBaseline:
    """Recommend globally popular movies independent of user."""

    def __init__(self, top_k: int = 100):
        self.top_k = top_k
        self._ranking: List[int] = []

    def fit(self, interactions: pd.DataFrame, item_col: str = "movie_id") -> "PopularityBaseline":
        if interactions.empty:
            self._ranking = []
            return self

        counts = Counter(interactions[item_col])
        self._ranking = [item for item, _ in counts.most_common(self.top_k)]
        return self

    def recommend(self, users: Sequence[int], k: int = 10) -> Dict[int, List[int]]:
        truncated = self._ranking[:k]
        return {int(user): truncated for user in users}
