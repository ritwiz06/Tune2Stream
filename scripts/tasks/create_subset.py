#!/usr/bin/env python3
"""Create user-subsetted datasets for rapid prototyping."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=str, default="data/processed/sessions.parquet")
    parser.add_argument("--movie-sessions", type=str, default="data/processed/movie_sessions.parquet")
    parser.add_argument("--spotify-sessions", type=str, default="data/processed/spotify_sessions.parquet")
    parser.add_argument("--output-dir", type=str, default="data/processed_small")
    parser.add_argument("--val-users", type=int, default=1000)
    parser.add_argument("--other-users", type=int, default=4000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = pd.read_parquet(args.sessions)
    val_users = sessions[sessions["split"] == "val"]["user_id"].drop_duplicates().head(args.val_users)
    other_users = sessions[~sessions["user_id"].isin(val_users)]["user_id"].drop_duplicates().head(args.other_users)
    users = pd.concat([val_users, other_users]).unique()

    subset = sessions[sessions["user_id"].isin(users)]
    subset.to_parquet(out_dir / "sessions.parquet", index=False)
    print(f"Saved sessions subset: {len(subset)} rows, {(subset['split']=='val').sum()} val rows.")

    movie_sessions = pd.read_parquet(args.movie_sessions)
    movie_sessions[movie_sessions["user_id"].isin(users)].to_parquet(out_dir / "movie_sessions.parquet", index=False)
    print("Saved movie sessions subset.")

    spotify_sessions = pd.read_parquet(args.spotify_sessions)
    spotify_sessions[spotify_sessions["user_id"].isin(users)].to_parquet(out_dir / "spotify_sessions.parquet", index=False)
    print("Saved Spotify sessions subset.")


if __name__ == "__main__":
    main()
