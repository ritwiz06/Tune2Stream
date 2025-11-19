#!/usr/bin/env python3
"""Train personalized recommenders on the medium dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import scipy.sparse as sp
import implicit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=str, default="data/processed_medium/sessions.parquet")
    parser.add_argument("--output", type=str, default="data/processed_medium/recs_model.json")
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--regularization", type=float, default=0.01)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--top-k", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions = pd.read_parquet(args.sessions)
    if "split" in sessions.columns:
        sessions = sessions[sessions["split"] != "val"]
    user_ids = {uid: idx for idx, uid in enumerate(sessions["user_id"].unique())}
    item_ids = {iid: idx for idx, iid in enumerate(sessions["movie_id"].unique())}
    rows = sessions["user_id"].map(user_ids)
    cols = sessions["movie_id"].map(item_ids)
    data = [1.0] * len(sessions)
    matrix = sp.csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(item_ids)))

    model = implicit.als.AlternatingLeastSquares(
        factors=args.factors,
        regularization=args.regularization,
        iterations=args.iterations,
    )
    model.fit(matrix)

    id_lookup = {idx: uid for uid, idx in user_ids.items()}
    movie_lookup = {idx: mid for mid, idx in item_ids.items()}
    recommendations = {}
    for uid, uidx in user_ids.items():
        user_row = matrix[uidx]
        rec_ids, _ = model.recommend(uidx, user_row, N=args.top_k)
        recommendations[str(uid)] = [str(movie_lookup[i]) for i in rec_ids]

    Path(args.output).write_text(json.dumps(recommendations))
    print(f"Saved recommendations for {len(recommendations)} users to {args.output}.")


if __name__ == "__main__":
    main()
