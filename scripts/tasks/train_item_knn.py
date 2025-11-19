#!/usr/bin/env python3
"""Train an item-based KNN recommender using implicit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import scipy.sparse as sp
from implicit.nearest_neighbours import ItemItemRecommender


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=str, default="data/processed_large/sessions.parquet")
    parser.add_argument("--output", type=str, default="data/processed_large/recs_knn.json")
    parser.add_argument("--k-neighbors", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--min-count", type=int, default=1, help="Drop items with interactions fewer than this count")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions = pd.read_parquet(args.sessions)
    if "split" in sessions.columns:
        sessions = sessions[sessions["split"] != "val"]

    if args.min_count > 1:
        item_counts = sessions["movie_id"].value_counts()
        keep_items = item_counts[item_counts >= args.min_count].index
        sessions = sessions[sessions["movie_id"].isin(keep_items)]

    user_ids = {uid: idx for idx, uid in enumerate(sessions["user_id"].unique())}
    movie_ids = {mid: idx for idx, mid in enumerate(sessions["movie_id"].unique())}

    rows = sessions["user_id"].map(user_ids)
    cols = sessions["movie_id"].map(movie_ids)
    data = [1.0] * len(sessions)
    matrix = sp.csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(movie_ids)))

    model = ItemItemRecommender(K=args.k_neighbors)
    model.fit(matrix)

    movie_lookup = {idx: mid for mid, idx in movie_ids.items()}
    recommendations: dict[str, list[str]] = {}
    for uid, uidx in user_ids.items():
        user_row = matrix[uidx]
        rec_ids, _ = model.recommend(uidx, user_row, N=args.top_k)
        recommendations[str(uid)] = [str(movie_lookup[i]) for i in rec_ids]

    Path(args.output).write_text(json.dumps(recommendations))
    print(f"Saved KNN recommendations for {len(recommendations)} users to {args.output}.")


if __name__ == "__main__":
    main()
