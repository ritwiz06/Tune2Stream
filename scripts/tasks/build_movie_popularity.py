#!/usr/bin/env python3
"""Compute movie interaction counts to identify long-tail candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=str, default="data/processed_large/sessions.parquet")
    parser.add_argument("--output", type=str, default="data/processed_large/movie_popularity.json")
    parser.add_argument("--split", type=str, default="train", help="Only count interactions where split != 'val'")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.sessions)
    df = df.copy()
    df["movie_id"] = df["movie_id"].astype(int)
    if "split" in df.columns:
        df = df[df["split"] != "val"]

    counts = df["movie_id"].value_counts().to_dict()
    Path(args.output).write_text(json.dumps({str(mid): int(cnt) for mid, cnt in counts.items()}))
    print(f"Saved popularity counts for {len(counts)} movies to {args.output}.")


if __name__ == "__main__":
    main()
