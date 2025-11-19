#!/usr/bin/env python3
"""Merge MovieLens metadata for a given subset and fetch poster URLs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie-sessions", type=str, default="data/processed_small/movie_sessions.parquet")
    parser.add_argument("--movies-csv", type=str, default="data/raw/movielens/movies.csv")
    parser.add_argument("--links-csv", type=str, default="data/raw/movielens/links.csv")
    parser.add_argument("--output-dir", type=str, default="data/processed_small")
    parser.add_argument("--tmdb-key", type=str, default=os.environ.get("TMDB_API_KEY", ""))
    parser.add_argument("--limit", type=int, default=5000, help="Optional limit for testing poster fetches")
    return parser.parse_args()


def fetch_poster(tmdb_id: str, api_key: str) -> str:
    if not api_key or not tmdb_id or tmdb_id == "nan":
        return ""
    url = f"https://api.themoviedb.org/3/movie/{int(float(tmdb_id))}?api_key={api_key}&language=en-US"
    resp = requests.get(url, timeout=10)
    if resp.ok:
        path = resp.json().get("poster_path")
        if path:
            return f"https://image.tmdb.org/t/p/w342{path}"
    return ""


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    movies_df = pd.read_csv(args.movies_csv)
    links_df = pd.read_csv(args.links_csv)
    sessions_df = pd.read_parquet(args.movie_sessions)
    sessions_df["movie_id"] = sessions_df["movie_id"].astype(int)

    merged = sessions_df.merge(movies_df, left_on="movie_id", right_on="movieId", how="left")
    merged = merged.merge(links_df[["movieId", "tmdbId"]], left_on="movie_id", right_on="movieId", how="left")
    metadata = merged[["movie_id", "title", "genres", "tmdbId"]].drop_duplicates()

    if args.tmdb_key:
        limited = metadata.head(args.limit) if args.limit else metadata
        posters = limited["tmdbId"].apply(lambda tid: fetch_poster(str(tid), args.tmdb_key))
        metadata.loc[limited.index, "poster_url"] = posters
    else:
        metadata["poster_url"] = ""

    metadata.to_parquet(out_dir / "movie_metadata.parquet", index=False)
    metadata.rename(columns={"movie_id": "artist_id", "title": "artist_name"}).to_parquet(
        out_dir / "artist_metadata.parquet", index=False
    )
    print(f"Saved metadata (rows={len(metadata)}). Posters fetched: {metadata['poster_url'].astype(bool).sum()}.")


if __name__ == "__main__":
    main()
