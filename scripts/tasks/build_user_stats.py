#!/usr/bin/env python3
"""Compute per-user stats for dynamic weighting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie-sessions", type=str, default="data/processed_large/sessions.parquet")
    parser.add_argument("--spotify-sessions", type=str, default="data/processed_large/spotify_sessions.parquet")
    parser.add_argument("--output", type=str, default="data/processed_large/user_stats.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    movie_df = pd.read_parquet(args.movie_sessions)
    movie_df = movie_df.copy()
    movie_df = movie_df[movie_df.get("split", "train") != "val"]
    movie_counts = movie_df.groupby("user_id")["movie_id"].nunique()

    spotify_df = pd.read_parquet(args.spotify_sessions)
    spotify_df = spotify_df.copy()
    track_col = "track_id" if "track_id" in spotify_df.columns else "item_id"
    artist_col = "artist_id" if "artist_id" in spotify_df.columns else "artist_name" if "artist_name" in spotify_df.columns else None
    track_counts = spotify_df.groupby("user_id")[track_col].nunique()
    if artist_col:
        artist_counts = spotify_df.groupby("user_id")[artist_col].nunique()
    else:
        artist_counts = pd.Series(0, index=track_counts.index)

    stats = {}
    for user_id in set(movie_counts.index) | set(track_counts.index):
        user_key = str(user_id)
        stats[user_key] = {
            "movie_interactions": int(movie_counts.get(user_id, 0)),
            "track_count": int(track_counts.get(user_id, 0)),
            "artist_count": int(artist_counts.get(user_id, 0)),
        }
    Path(args.output).write_text(json.dumps(stats))
    print(f"Saved stats for {len(stats)} users to {args.output}.")


if __name__ == "__main__":
    main()
