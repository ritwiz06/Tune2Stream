"""Generate cross-domain links between artists/tracks and movies."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd
import numpy as np


def generate_link_candidates(
    artist_metadata: pd.DataFrame,
    movie_metadata: pd.DataFrame,
    soundtrack_dir: Path | None = None,
    *,
    artist_graph_embeddings: Optional[Dict[str, np.ndarray]] = None,
    movie_graph_embeddings: Optional[Dict[str, np.ndarray]] = None,
    embedding_similarity_threshold: float = 0.4,
) -> pd.DataFrame:
    """Produce candidate pairs using heuristics on metadata fields."""
    if artist_metadata.empty or movie_metadata.empty:
        return pd.DataFrame(columns=["artist_id", "movie_id", "reason"])

    candidates = []
    movie_titles = movie_metadata[["movie_id", "title", "genres"]].copy()
    for _, artist in artist_metadata.iterrows():
        artist_name = artist.get("artist_name", "").lower()
        for _, movie in movie_titles.iterrows():
            title = str(movie.get("title", "")).lower()
            if artist_name and artist_name in title:
                candidates.append(
                    {
                        "artist_id": artist.get("artist_id"),
                        "movie_id": movie.get("movie_id"),
                        "reason": "name-match",
                    }
                )
            if artist_graph_embeddings and movie_graph_embeddings:
                artist_id = str(artist.get("artist_id"))
                movie_id = str(movie.get("movie_id"))
                artist_vec = artist_graph_embeddings.get(artist_id)
                movie_vec = movie_graph_embeddings.get(movie_id)
                if artist_vec is not None and movie_vec is not None:
                    sim = float(np.dot(artist_vec, movie_vec) / (np.linalg.norm(artist_vec) * np.linalg.norm(movie_vec) + 1e-8))
                    if sim >= embedding_similarity_threshold:
                        candidates.append(
                            {
                                "artist_id": artist.get("artist_id"),
                                "movie_id": movie.get("movie_id"),
                                "reason": f"gnn-sim:{sim:.3f}",
                            }
                        )

    frame = pd.DataFrame(candidates)
    if frame.empty:
        return frame
    return frame.drop_duplicates(subset=["artist_id", "movie_id", "reason"]).reset_index(drop=True)
