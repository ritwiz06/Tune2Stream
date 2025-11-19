#!/usr/bin/env python3
"""Re-rank recommendation lists using MMR + long-tail boost."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, required=True, help="Input recommendations JSON")
    parser.add_argument("--movie-metadata", type=str, required=True, help="Parquet metadata with movie_id + genres")
    parser.add_argument("--popularity", type=str, required=True, help="JSON mapping movie_id -> popularity count")
    parser.add_argument("--alpha", type=float, default=0.7, help="Relevance weight for MMR (0-1)")
    parser.add_argument("--tail-boost", type=float, default=0.0, help="Additional weight for low-popularity items")
    parser.add_argument("--candidate-top-k", type=int, default=200, help="How many input items to consider before reranking")
    parser.add_argument("--top-k", type=int, default=100, help="Final list size")
    parser.add_argument("--max-users", type=int, default=None, help="Optionally limit number of users processed (for chunking/debug)")
    parser.add_argument("--output", type=str, default="data/processed_large/recs_hybrid_mmr.json")
    return parser.parse_args()


def genre_map(metadata: pd.DataFrame) -> Dict[str, Set[str]]:
    def tokenize(genres: str) -> Set[str]:
        if not isinstance(genres, str):
            return set()
        return {g.strip().lower() for g in genres.split("|") if g.strip()}

    return {str(row["movie_id"]): tokenize(row["genres"]) for _, row in metadata.iterrows()}


def similarity(g1: Set[str], g2: Set[str]) -> float:
    if not g1 or not g2:
        return 0.0
    inter = len(g1 & g2)
    if inter == 0:
        return 0.0
    union = len(g1 | g2)
    return inter / union if union > 0 else 0.0


def mmr_rerank(
    items: List[str],
    relevance_scores: Dict[str, float],
    genres: Dict[str, Set[str]],
    popularity: Dict[str, float],
    alpha: float,
    tail_boost: float,
    top_k: int,
) -> List[str]:
    selected: List[str] = []
    cand = items.copy()
    max_pop = max(popularity.values() or [1.0])
    while cand and len(selected) < top_k:
        best_item = None
        best_score = float("-inf")
        for item in cand:
            rel = relevance_scores.get(item, 0.0)
            pop_val = popularity.get(item, 0.0) / max_pop if max_pop else 0.0
            tail_factor = 1.0 + tail_boost * (1.0 - pop_val)
            diversity_penalty = 0.0
            if selected:
                max_sim = max(similarity(genres.get(item, set()), genres.get(sel, set())) for sel in selected)
                diversity_penalty = (1 - alpha) * max_sim
            score = alpha * rel * tail_factor - diversity_penalty
            if score > best_score:
                best_score = score
                best_item = item
        if best_item is None:
            break
        selected.append(best_item)
        cand.remove(best_item)
    return selected


def main() -> None:
    args = parse_args()
    recs = json.loads(Path(args.input).read_text())
    metadata = pd.read_parquet(args.movie_metadata)[["movie_id", "genres"]]
    genre_lookup = genre_map(metadata)
    popularity = {str(k): float(v) for k, v in json.loads(Path(args.popularity).read_text()).items()}
    reranked: Dict[str, List[str]] = {}

    processed = 0
    for uid, items in recs.items():
        if args.max_users and processed >= args.max_users:
            break
        candidates = items[: args.candidate_top_k]
        relevance = {item: 1.0 / (idx + 1) for idx, item in enumerate(candidates)}
        reranked[uid] = mmr_rerank(
            candidates,
            relevance,
            genre_lookup,
            popularity,
            args.alpha,
            args.tail_boost,
            args.top_k,
        )
        processed += 1

    Path(args.output).write_text(json.dumps(reranked))
    print(f"Saved MMR reranked recommendations for {len(reranked)} users to {args.output}.")


if __name__ == "__main__":
    main()
