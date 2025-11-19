#!/usr/bin/env python3
"""Ingest Amazon Digital Music and Movies & TV reviews."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse


def read_reviews(path: str, domain: str, max_rows: int | None = None) -> pd.DataFrame:
    df = pd.read_json(path, lines=True, nrows=max_rows)
    df = df.rename(
        columns={
            "reviewerID": "user_id",
            "asin": "item_id",
            "unixReviewTime": "timestamp",
            "overall": "rating",
            "summary": "title",
        }
    )
    if "reviewText" in df.columns:
        df = df.rename(columns={"reviewText": "review"})
    elif "text" in df.columns:
        df = df.rename(columns={"text": "review"})
    else:
        df["review"] = ""

    if "timestamp" not in df.columns and "reviewTime" in df.columns:
        df["timestamp"] = pd.to_datetime(df["reviewTime"], errors="coerce")

    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    df["domain"] = domain
    df["label"] = 1
    return df[["user_id", "item_id", "timestamp", "rating", "title", "review", "domain", "label"]]


def build_metadata(df: pd.DataFrame) -> pd.DataFrame:
    meta = (
        df.groupby("item_id")
        .agg(
            title=("title", "first"),
            review=("review", lambda x: " ".join(x.astype(str).tolist())),
            rating=("rating", "mean"),
            domain=("domain", "first"),
        )
        .reset_index()
    )
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--music-data", type=str, required=True)
    parser.add_argument("--movie-data", type=str, required=True)
    parser.add_argument("--output-interactions", type=str, required=True)
    parser.add_argument("--output-meta", type=str, required=True)
    parser.add_argument("--output-tfidf-music", type=str, required=True)
    parser.add_argument("--output-tfidf-movie", type=str, required=True)
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional number of rows to load per domain")
    return parser.parse_args()


def save_tfidf(meta: pd.DataFrame, path: str, max_features: int) -> None:
    text = (meta["title"].fillna("") + " " + meta["review"].fillna("")).tolist()
    vectorizer = TfidfVectorizer(max_features=max_features)
    matrix = vectorizer.fit_transform(text)
    sparse.save_npz(path, matrix)
    vocab_path = Path(path).with_suffix(".vocab.json")
    vocab_serializable = {str(k): int(v) for k, v in vectorizer.vocabulary_.items()}
    vocab_path.write_text(json.dumps(vocab_serializable))


def main() -> None:
    args = parse_args()
    music_reviews = read_reviews(args.music_data, "amazon_music", args.max_rows)
    movie_reviews = read_reviews(args.movie_data, "amazon_movie", args.max_rows)
    interactions = pd.concat([music_reviews, movie_reviews], ignore_index=True)
    interactions.to_parquet(args.output_interactions, index=False)
    print(f"Saved {len(interactions)} Amazon interactions to {args.output_interactions}")

    meta = build_metadata(interactions)
    meta.to_parquet(args.output_meta, index=False)
    print(f"Saved metadata to {args.output_meta}")

    save_tfidf(meta[meta["domain"] == "amazon_music"], args.output_tfidf_music, args.max_features)
    save_tfidf(meta[meta["domain"] == "amazon_movie"], args.output_tfidf_movie, args.max_features)
    print("Saved TF-IDF matrices for Amazon domains.")


if __name__ == "__main__":
    main()
