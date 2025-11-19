#!/usr/bin/env python3
"""Inject TF-IDF based long-tail recommendations for diversity/cold-start handling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=str, required=True, help="Base recommendation JSON (ALS/ensemble)")
    parser.add_argument("--tfidf", type=str, required=True, help="TF-IDF recommendation JSON")
    parser.add_argument("--popularity", type=str, required=True, help="Movie popularity JSON")
    parser.add_argument("--output", type=str, default="data/processed_large/recs_hybrid_serendipity.json")
    parser.add_argument("--primary-k", type=int, default=7, help="Number of base recommendations to keep first")
    parser.add_argument("--top-k", type=int, default=120)
    parser.add_argument("--tail-threshold", type=int, default=50, help="Max interaction count to consider 'cold start'")
    parser.add_argument("--max-serendipity", type=int, default=3, help="Number of TF-IDF slots to inject")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = json.loads(Path(args.base).read_text())
    tfidf = json.loads(Path(args.tfidf).read_text())
    popularity = json.loads(Path(args.popularity).read_text())

    tail_movies = {mid for mid, cnt in popularity.items() if cnt <= args.tail_threshold}
    serendipitous: dict[str, list[str]] = {}

    for uid, base_list in base.items():
        final = []
        seen = set()
        base_iter = iter(base_list)
        while len(final) < args.primary_k:
            try:
                movie = next(base_iter)
            except StopIteration:
                break
            if movie not in seen:
                final.append(movie)
                seen.add(movie)

        tfidf_list = tfidf.get(uid, [])
        injected = 0
        for movie in tfidf_list:
            if len(final) >= args.top_k or injected >= args.max_serendipity:
                break
            if movie in seen:
                continue
            if movie not in tail_movies:
                continue
            final.append(movie)
            seen.add(movie)
            injected += 1

        for movie in base_list:
            if len(final) >= args.top_k:
                break
            if movie not in seen:
                final.append(movie)
                seen.add(movie)

        if len(final) < args.top_k:
            for movie in tfidf_list:
                if len(final) >= args.top_k:
                    break
                if movie not in seen:
                    final.append(movie)
                    seen.add(movie)

        serendipitous[uid] = final[: args.top_k]

    Path(args.output).write_text(json.dumps(serendipitous))
    print(f"Saved serendipity-enhanced recommendations for {len(serendipitous)} users to {args.output}.")


if __name__ == "__main__":
    main()
