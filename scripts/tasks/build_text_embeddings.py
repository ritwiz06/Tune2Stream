#!/usr/bin/env python3
"""Encode metadata rows with Sentence-BERT and save embeddings."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, required=True, help="Parquet/CSV metadata file")
    parser.add_argument(
        "--text-columns",
        type=str,
        nargs="+",
        default=["title", "overview"],
        help="Columns to concatenate for text encoding",
    )
    parser.add_argument("--id-column", type=str, default="movie_id", help="Column used as item id")
    parser.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=str, required=True, help="Path to save .npz with ids + embeddings")
    return parser.parse_args()


def load_metadata(path: str) -> pd.DataFrame:
    if path.endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_parquet(path)


def main() -> None:
    args = parse_args()
    df = load_metadata(args.input)
    missing_cols = [col for col in args.text_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns {missing_cols} in {args.input}")
    if args.id_column not in df.columns:
        raise ValueError(f"Missing id column {args.id_column} in {args.input}")

    df = df.dropna(subset=[args.id_column]).copy()
    df[args.id_column] = df[args.id_column].astype(str)
    texts: List[str] = []
    for row in df[args.text_columns].itertuples(index=False):
        parts = [str(val) for val in row if isinstance(val, str)]
        texts.append(" ".join(parts))

    model = SentenceTransformer(args.model)
    embeddings = model.encode(texts, batch_size=args.batch_size, convert_to_numpy=True, show_progress_bar=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, ids=df[args.id_column].to_numpy(), embeddings=embeddings)
    print(f"Saved embeddings for {len(df)} rows to {output}")


if __name__ == "__main__":
    main()
