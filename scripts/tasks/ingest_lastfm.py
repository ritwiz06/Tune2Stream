#!/usr/bin/env python3
"""Ingest LastFM listening history and align with Spotify MPD items."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd
from rapidfuzz import process, fuzz

from tune2stream.data.sessionizer import Sessionizer


def normalize(text: str) -> str:
    return (
        text.lower()
        .strip()
        .replace("-", " ")
        .replace("_", " ")
    )


def build_lookup(df: pd.DataFrame) -> Dict[str, str]:
    df = df.dropna(subset=["track_name"])
    df["norm"] = (df["track_name"].astype(str) + " " + df.get("artist_name", "").astype(str)).apply(normalize)
    return dict(zip(df["norm"], df["track_id"]))


COLUMN_ALIASES = {
    "user_id": ["user_id", "userid", "userID", "user"],
    "artist_name": ["artist_name", "artist", "artistName", "artistname"],
    "track_name": ["track_name", "track", "trackName", "trackname", "song", "song_name", "title"],
    "timestamp": ["timestamp", "unix_timestamp", "time", "play_timestamp"],
    "playcount": ["playcount", "play_count", "weight", "listeningcount", "count"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lastfm", type=str, required=True)
    parser.add_argument("--spotify", type=str, required=True, help="Spotify sessions parquet with track metadata")
    parser.add_argument("--output-interactions", type=str, required=True)
    parser.add_argument("--output-sessions", type=str, required=True)
    parser.add_argument("--chunk-size", type=int, default=500000)
    parser.add_argument("--session-gap-minutes", type=int, default=30)
    parser.add_argument("--delimiter", type=str, default="\t", help="Delimiter used in the LastFM file (default: tab)")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional limit for number of LastFM rows to process")
    parser.add_argument("--enable-fuzzy", action="store_true", help="Enable fuzzy matching fallback (slower).")
    return parser.parse_args()


def load_lastfm_chunks(path: str, chunk_size: int, delimiter: str) -> Iterable[pd.DataFrame]:
    path_obj = Path(path)
    is_parquet = path_obj.suffix in {".parquet", ".parq", ".pq"} or path_obj.name.endswith(".gz.parquet")
    if is_parquet:
        df = pd.read_parquet(path)
        if chunk_size and len(df) > chunk_size:
            for start in range(0, len(df), chunk_size):
                yield df.iloc[start : start + chunk_size].copy()
        else:
            yield df
    else:
        reader = pd.read_csv(path, chunksize=chunk_size, sep=delimiter)
        for chunk in reader:
            yield chunk


def rename_with_aliases(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = canonical
    df = df.rename(columns=rename_map)
    required = ["user_id", "artist_name", "track_name", "timestamp"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns {missing} after renaming. "
            "Ensure the LastFM file includes user/artist/track/timestamp information."
        )
    return df


def map_track(row, lookup, choices, enable_fuzzy: bool):
    key = normalize(f"{row['track_name']} {row['artist_name']}")
    if key in lookup:
        return lookup[key], "spotify"
    if enable_fuzzy:
        match = process.extractOne(key, choices, scorer=fuzz.token_sort_ratio)
        if match and match[1] >= 90:
            return lookup[match[0]], "spotify"
    synthetic = hashlib.md5(key.encode()).hexdigest()
    return f"lfm_{synthetic}", "lastfm"


def main() -> None:
    args = parse_args()
    spotify_df = pd.read_parquet(args.spotify).drop_duplicates(subset=["track_id"])
    if "track_name" not in spotify_df.columns:
        raise ValueError("Spotify parquet must contain track_name for alignment.")
    lookup = build_lookup(spotify_df)
    lookup_choices = list(lookup.keys())

    lastfm_iter = load_lastfm_chunks(args.lastfm, args.chunk_size, args.delimiter)
    interactions = []
    processed = 0
    chunk_idx = 0
    for chunk in lastfm_iter:
        chunk_idx += 1
        if args.max_rows is not None:
            remaining = args.max_rows - processed
            if remaining <= 0:
                break
            chunk = chunk.head(remaining)
        print(f"[ingest_lastfm] Processing chunk {chunk_idx} with {len(chunk)} rows", flush=True)
        chunk = rename_with_aliases(chunk)
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], unit="s", errors="coerce")
        chunk = chunk.dropna(subset=["timestamp", "track_name"])
        mapped = chunk.apply(
            lambda row: map_track(row, lookup, lookup_choices, args.enable_fuzzy),
            axis=1,
            result_type="expand",
        )
        print(f"[ingest_lastfm] Chunk {chunk_idx} mapping finished", flush=True)
        chunk["item_id"] = mapped[0]
        chunk["source"] = mapped[1]
        if "playcount" in chunk.columns:
            chunk["play_count"] = pd.to_numeric(chunk["playcount"], errors="coerce").fillna(1)
        else:
            chunk["play_count"] = 1
        interactions.append(chunk[["user_id", "item_id", "artist_name", "track_name", "timestamp", "source", "play_count"]])
        processed += len(chunk)
        if args.max_rows is not None and processed >= args.max_rows:
            break

    full = pd.concat(interactions, ignore_index=True)
    full.to_parquet(args.output_interactions, index=False)
    print(f"Saved {len(full)} interactions to {args.output_interactions}")

    sessionizer = Sessionizer.from_minutes(args.session_gap_minutes)
    sessions = sessionizer.run(full.rename(columns={"user_id": "user_id", "timestamp": "timestamp"}))
    sessions.to_parquet(args.output_sessions, index=False)
    print(f"Saved sessionized data to {args.output_sessions}")


if __name__ == "__main__":
    main()
