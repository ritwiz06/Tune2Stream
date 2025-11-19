#!/usr/bin/env python3
"""Generate TF-IDF content-based movie recommendations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=str, default="data/processed_large/sessions.parquet")
    parser.add_argument("--tfidf-vectorizer", type=str, default="data/processed_large/movie_tfidf_vectorizer.joblib")
    parser.add_argument("--tfidf-matrix", type=str, default="data/processed_large/movie_tfidf.npz")
    parser.add_argument("--output", type=str, default="data/processed_large/recs_tfidf.json")
    parser.add_argument("--top-k", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions = pd.read_parquet(args.sessions)
    train_sessions = sessions[sessions.get("split", "train") != "val"]

    stored = joblib.load(args.tfidf_vectorizer)
    movie_ids = stored["movie_ids"]
    matrix = sparse.load_npz(args.tfidf_matrix).astype(np.float32)
    movie_index = {int(mid): idx for idx, mid in enumerate(movie_ids)}

    user_groups = train_sessions.groupby("user_id")["movie_id"].apply(list)
    recommendations: dict[str, list[str]] = {}

    for uid, movies in user_groups.items():
        idxs = [movie_index.get(int(mid)) for mid in movies if movie_index.get(int(mid)) is not None]
        if not idxs:
            continue
        profiles = matrix[idxs]
        profile = profiles.mean(axis=0)
        scores = profile @ matrix.T  # 1 x n_movies
        scores = np.asarray(scores).flatten()
        ranked = np.argsort(-scores)[: args.top_k]
        recommendations[str(uid)] = [str(movie_ids[r]) for r in ranked]

    Path(args.output).write_text(json.dumps(recommendations))
    print(f"Saved TF-IDF recommendations for {len(recommendations)} users to {args.output}.")


if __name__ == "__main__":
    main()
