#!/usr/bin/env python3
"""Train a logistic-regression reranker using ALS/two-tower/SASRec scores + metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def load_recs(path: Path) -> Dict[str, List[str]]:
    return json.loads(path.read_text()) if path.exists() else {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--als", type=str, default="data/processed_large/recs_model.json")
    parser.add_argument("--two-tower", type=str, default="data/processed_large/recs_two_tower.json")
    parser.add_argument("--sasrec", type=str, default="data/processed_large/recs_sasrec.json")
    parser.add_argument("--tfidf", type=str, default="data/processed_large/recs_tfidf.json")
    parser.add_argument("--ground-truth", type=str, default="data/processed_large/ground_truth.json")
    parser.add_argument("--movie-popularity", type=str, default="data/processed_large/movie_popularity.json")
    parser.add_argument("--output-model", type=str, default="data/processed_large/meta_reranker.joblib")
    parser.add_argument("--output-recs", type=str, default="data/processed_large/recs_meta.json")
    parser.add_argument("--top-k", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import joblib

    als = load_recs(Path(args.als))
    two_tower = load_recs(Path(args.two_tower))
    sasrec = load_recs(Path(args.sasrec))
    tfidf = load_recs(Path(args.tfidf))
    gt = {str(k): set(v) for k, v in json.loads(Path(args.ground_truth).read_text()).items()}
    popularity = {str(k): v for k, v in json.loads(Path(args.movie_popularity).read_text()).items()}

    def collect_features(user_id: str, items: List[str]) -> pd.DataFrame:
        features = []
        user_als = als.get(user_id, [])
        user_two = two_tower.get(user_id, [])
        user_sas = sasrec.get(user_id, [])
        user_tfidf = tfidf.get(user_id, [])
        for item in items:
            features.append(
                {
                    "user_id": user_id,
                    "movie_id": item,
                    "score_als": 1.0 / (1 + als.get(user_id, []).index(item)) if item in als.get(user_id, []) else 0.0,
                    "score_two_tower": 1.0 / (1 + two_tower.get(user_id, []).index(item))
                    if item in two_tower.get(user_id, [])
                    else 0.0,
                    "score_sasrec": 1.0 / (1 + sasrec.get(user_id, []).index(item))
                    if item in sasrec.get(user_id, [])
                    else 0.0,
                    "score_tfidf": 1.0 / (1 + tfidf.get(user_id, []).index(item))
                    if item in tfidf.get(user_id, [])
                    else 0.0,
                    "popularity": popularity.get(item, 0),
                    "label": 1 if item in gt.get(user_id, set()) else 0,
                }
            )
        return pd.DataFrame(features)

    rows = []
    for user_id in gt.keys():
        base = list(dict.fromkeys(als.get(user_id, [])[: args.top_k] + sasrec.get(user_id, [])[: args.top_k]))
        if not base:
            continue
        rows.append(collect_features(user_id, base))

    data = pd.concat(rows, ignore_index=True)
    X = data[["score_als", "score_two_tower", "score_sasrec", "score_tfidf", "popularity"]].values
    y = data["label"].values
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    preds = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, preds)
    print(f"Meta-reranker AUC: {auc:.4f}")

    joblib.dump(model, args.output_model)

    new_recs: Dict[str, List[str]] = {}
    for user_id in gt.keys():
        candidates = list(dict.fromkeys(als.get(user_id, [])[: args.top_k] + sasrec.get(user_id, [])[: args.top_k]))
        feats = collect_features(user_id, candidates)
        X_test = feats[["score_als", "score_two_tower", "score_sasrec", "score_tfidf", "popularity"]].values
        scores = model.predict_proba(X_test)[:, 1]
        ranked = feats.assign(score=scores).sort_values("score", ascending=False)
        new_recs[user_id] = ranked["movie_id"].tolist()[: args.top_k]

    Path(args.output_recs).write_text(json.dumps(new_recs))
    print(f"Saved reranked recs for {len(new_recs)} users to {args.output_recs}.")


if __name__ == "__main__":
    main()
