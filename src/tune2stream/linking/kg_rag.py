"""KG-RAG helpers for link justification."""
from __future__ import annotations

from typing import Iterable

import pandas as pd

from tune2stream.knowledge import KGRAGPipeline


def enrich_with_kg_evidence(
    candidates: pd.DataFrame,
    pipeline: KGRAGPipeline,
    *,
    artist_col: str = "artist_id",
    movie_col: str = "movie_id",
) -> pd.DataFrame:
    """Attach KG-derived evidence summaries to candidate links."""
    if candidates.empty:
        return candidates.assign(evidence_summary=[])

    enriched = candidates.copy()
    nodes = set(enriched[artist_col].dropna().astype(str)) | set(enriched[movie_col].dropna().astype(str))
    retrievals = {result.source: result for result in pipeline.retrieve(nodes)}

    summaries = []
    for _, row in enriched.iterrows():
        artist_key = str(row.get(artist_col))
        movie_key = str(row.get(movie_col))
        artist_summary = retrievals.get(artist_key)
        movie_summary = retrievals.get(movie_key)
        segments = []
        if artist_summary:
            segments.append(f"Artist: {artist_summary.summary}")
        if movie_summary:
            segments.append(f"Movie: {movie_summary.summary}")
        summaries.append(" | ".join(segments) if segments else "")

    enriched["evidence_summary"] = summaries
    return enriched
