#!/usr/bin/env python3
"""Generate cross-domain link candidates with optional KG evidence."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tune2stream.config import load_config
from tune2stream.linking import generate_link_candidates, score_links
from tune2stream.utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artists", type=str, required=True, help="Path to artist metadata parquet/csv")
    parser.add_argument("--movies", type=str, required=True, help="Path to movie metadata parquet/csv")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on rows per table to sample for candidate generation")
    parser.add_argument("--output", type=str, default="data/processed/link_candidates.parquet")
    parser.add_argument("--config", type=str, default="configs/data_ingest.yaml")
    return parser.parse_args()


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".tsv"}:
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def main() -> None:
    args = parse_args()
    setup_logging()
    artist_df = load_table(Path(args.artists))
    movie_df = load_table(Path(args.movies))

    if args.limit:
        artist_df = artist_df.head(args.limit)
        movie_df = movie_df.head(args.limit)

    candidates = generate_link_candidates(artist_df, movie_df)
    scored = score_links(candidates)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)
    print(f"Wrote {len(scored)} link candidates to {output_path}")


if __name__ == "__main__":
    main()
