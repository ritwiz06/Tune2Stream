"""Confidence scoring for cross-domain link candidates."""
from __future__ import annotations

import pandas as pd


def score_links(candidates: pd.DataFrame, weight_name_match: float = 0.5, weight_genre_overlap: float = 0.5) -> pd.DataFrame:
    """Assign heuristic confidence scores to link candidates."""
    if candidates.empty:
        return candidates.assign(confidence=[])

    scores = []
    for _, row in candidates.iterrows():
        reason = row.get("reason", "")
        score = 0.0
        if "name-match" in reason:
            score += weight_name_match
        if "genre" in reason:
            score += weight_genre_overlap
        scores.append(min(score, 1.0))

    candidates = candidates.copy()
    candidates["confidence"] = scores
    return candidates
