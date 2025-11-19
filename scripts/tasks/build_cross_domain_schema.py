#!/usr/bin/env python3
"""Build unified cross-domain schema and link table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
from rapidfuzz import fuzz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--music-meta", type=str, required=True)
    parser.add_argument("--movie-meta", type=str, required=True)
    parser.add_argument("--amazon-meta", type=str, required=True)
    parser.add_argument("--output-items", type=str, required=True)
    parser.add_argument("--output-links", type=str, required=True)
    parser.add_argument("--max-music-links", type=int, default=10000, help="Max number of music items to consider for linking")
    parser.add_argument("--max-movie-links", type=int, default=5000, help="Max number of movie items to consider for linking")
    return parser.parse_args()


def normalize(text: str) -> str:
    return text.lower().strip()


def build_item_table(music_meta: pd.DataFrame, movie_meta: pd.DataFrame, amazon_meta: pd.DataFrame) -> pd.DataFrame:
    music_meta = music_meta.rename(
        columns={
            "track_id": "item_id",
            "track_name": "title",
            "artist_name": "creators",
        }
    )
    if "item_id" not in music_meta.columns and "track_uri" in music_meta.columns:
        music_meta = music_meta.rename(columns={"track_uri": "item_id"})
    if "creators" not in music_meta.columns and "artist" in music_meta.columns:
        music_meta = music_meta.rename(columns={"artist": "creators"})
    if "genres" not in music_meta.columns:
        music_meta["genres"] = ""
    music_meta["domain"] = "music"
    movie_meta = movie_meta.rename(columns={"genres": "genres"})
    movie_meta["domain"] = "movie"
    amazon_meta["domain"] = amazon_meta["domain"].fillna("amazon")
    items = pd.concat(
        [
            music_meta[["item_id", "title", "creators", "genres", "domain"]],
            movie_meta[["movie_id", "title", "genres"]].rename(columns={"movie_id": "item_id"}).assign(creators=""),
            amazon_meta[["item_id", "title", "review", "domain"]].assign(genres=""),
        ],
        ignore_index=True,
    )
    items = items.fillna("")
    items["item_id"] = items["item_id"].astype(str)
    return items.drop_duplicates(subset=["item_id"])


def build_links(items: pd.DataFrame, max_music: int | None = None, max_movie: int | None = None) -> pd.DataFrame:
    movies = items[items["domain"].str.contains("movie")]
    music = items[items["domain"].str.contains("music")]
    if max_movie:
        movies = movies.head(max_movie)
    if max_music:
        music = music.head(max_music)
    links = []
    for _, movie in movies.iterrows():
        movie_title = normalize(movie["title"])
        for _, song in music.iterrows():
            if not song["title"]:
                continue
            score = fuzz.partial_ratio(movie_title, normalize(song["title"]))
            if score >= 85:
                links.append(
                    {
                        "src_item_id": song["item_id"],
                        "tgt_item_id": movie["item_id"],
                        "link_type": "title_similarity",
                        "confidence": score / 100.0,
                    }
                )
    return pd.DataFrame(links)


def main() -> None:
    args = parse_args()
    music_meta = pd.read_parquet(args.music_meta)
    movie_meta = pd.read_parquet(args.movie_meta)
    amazon_meta = pd.read_parquet(args.amazon_meta)
    items = build_item_table(music_meta, movie_meta, amazon_meta)
    items.to_parquet(args.output_items, index=False)
    print(f"Saved unified item table with {len(items)} rows to {args.output_items}")

    link_df = build_links(items, max_music=args.max_music_links, max_movie=args.max_movie_links)
    link_df.to_parquet(args.output_links, index=False)
    print(f"Saved {len(link_df)} cross-domain links to {args.output_links}")


if __name__ == "__main__":
    main()
