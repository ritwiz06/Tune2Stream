#!/usr/bin/env python3
"""Rerank recommendation lists using cross-domain link evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recs", type=str, required=True, help="Input recommendations JSON")
    parser.add_argument("--links", type=str, required=True, help="Parquet with link candidates (optionally enriched)")
    parser.add_argument("--output", type=str, default="data/processed_large/recs_reranked.json")
    parser.add_argument("--explanations", type=str, default="data/processed_large/movie_explanations.json")
    parser.add_argument("--bonus", type=float, default=0.3, help="Score multiplier bonus for linked movies")
    parser.add_argument("--top-k", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recs = json.loads(Path(args.recs).read_text())
    links = pd.read_parquet(args.links)
    if "movie_id" not in links.columns:
        raise ValueError("Link parquet must contain movie_id column.")

    explanation_col = "evidence_summary" if "evidence_summary" in links.columns else "reason"
    links = links.dropna(subset=["movie_id", explanation_col])
    links["movie_id"] = links["movie_id"].astype(int)
    explanation_map = links.groupby("movie_id")[explanation_col].first().to_dict()

    reranked: dict[str, list[str]] = {}
    for uid, items in recs.items():
        scores = {}
        base = len(items)
        for idx, movie_id in enumerate(items[: args.top_k], start=1):
            movie_id = str(movie_id)
            base_score = (base - idx + 1)
            if int(movie_id) in explanation_map:
                base_score *= (1 + args.bonus)
            scores[movie_id] = max(scores.get(movie_id, 0.0), base_score)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: args.top_k]
        reranked[uid] = [mid for mid, _ in ranked]

    Path(args.output).write_text(json.dumps(reranked))
    Path(args.explanations).write_text(json.dumps({str(k): v for k, v in explanation_map.items()}))
    print(
        f"Saved reranked recommendations for {len(reranked)} users to {args.output}. "
        f"Captured explanations for {len(explanation_map)} movies."
    )


if __name__ == "__main__":
    main()
