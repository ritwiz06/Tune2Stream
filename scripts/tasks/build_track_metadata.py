#!/usr/bin/env python3
"""Fetch track artwork and names for Spotify subset."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tune2stream.data.spotify_helper import fetch_track_art


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spotify-sessions", type=str, default="data/processed_large/spotify_sessions.parquet")
    parser.add_argument("--output", type=str, default="data/processed_large/track_metadata.parquet")
    parser.add_argument("--limit", type=int, default=20000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.spotify_sessions)[["track_id", "track_name", "artist_name"]].drop_duplicates()
    if args.limit:
        df = df.head(args.limit)
    df["track_id"] = df["track_id"].astype(str)

    def _display(row):
        name = row.get("track_name") or row["track_id"]
        artist = row.get("artist_name")
        return f"{name} – {artist}" if artist else name

    df["display_name"] = df.apply(_display, axis=1)
    df["image_url"] = df.apply(lambda row: fetch_track_art(row.get("track_name") or "", row.get("artist_name") or ""), axis=1)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"Saved track metadata rows={len(df)}, images found={df['image_url'].astype(bool).sum()}.")


if __name__ == "__main__":
    main()
