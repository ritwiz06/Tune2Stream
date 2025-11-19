#!/usr/bin/env python3
"""Build TF-IDF vectors for movie metadata to support content-based scoring."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie-metadata", type=str, default="data/processed_large/movie_metadata.parquet")
    parser.add_argument("--output-vectorizer", type=str, default="data/processed_large/movie_tfidf_vectorizer.joblib")
    parser.add_argument("--output-matrix", type=str, default="data/processed_large/movie_tfidf.npz")
    parser.add_argument("--max-features", type=int, default=10000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = pd.read_parquet(args.movie_metadata).drop_duplicates(subset=["movie_id"])
    metadata["genres"] = metadata["genres"].fillna("")
    metadata["text"] = metadata["title"].fillna("") + " " + metadata["genres"]
    vectorizer = TfidfVectorizer(max_features=args.max_features)
    matrix = vectorizer.fit_transform(metadata["text"])

    Path(args.output_vectorizer).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "movie_ids": metadata["movie_id"].tolist()}, args.output_vectorizer)
    from scipy import sparse

    sparse.save_npz(args.output_matrix, matrix)
    print(f"Saved TF-IDF vectorizer and matrix for {matrix.shape[0]} movies.")


if __name__ == "__main__":
    main()
