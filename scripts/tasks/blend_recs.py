#!/usr/bin/env python3
"""Blend multiple recommendation lists into a single ranking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--als", type=str, required=True, help="ALS recommendations JSON")
    parser.add_argument("--knn", type=str, required=True, help="Item-KNN recommendations JSON")
    parser.add_argument("--two-tower", type=str, default=None, help="Optional two-tower recommendations JSON")
    parser.add_argument("--sasrec", type=str, default=None, help="Optional SASRec recommendations JSON")
    parser.add_argument("--output", type=str, default="data/processed_large/recs_hybrid.json")
    parser.add_argument("--weight-als", type=float, default=0.6, help="Weight for ALS list")
    parser.add_argument("--weight-knn", type=float, default=None, help="Weight for KNN list (defaults to remaining weight)")
    parser.add_argument("--weight-two-tower", type=float, default=0.0, help="Weight for two-tower list")
    parser.add_argument("--weight-sasrec", type=float, default=0.0, help="Weight for SASRec list")
    parser.add_argument("--top-k", type=int, default=100)
    return parser.parse_args()


def score_list(items: Iterable[str], weight: float) -> Dict[str, float]:
    items = list(items)
    base = len(items)
    return {item: weight * (base - idx) for idx, item in enumerate(items)}


def main() -> None:
    args = parse_args()
    sources: List[Tuple[str, Dict[str, List[str]], float]] = []
    als = json.loads(Path(args.als).read_text())
    sources.append(("als", als, args.weight_als))

    knn = json.loads(Path(args.knn).read_text())
    if args.weight_knn is None:
        remaining = 1.0 - args.weight_als - args.weight_two_tower - args.weight_sasrec
        weight_knn = max(0.0, remaining)
    else:
        weight_knn = args.weight_knn
    sources.append(("knn", knn, weight_knn))

    if args.two_tower:
        two_tower = json.loads(Path(args.two_tower).read_text())
        sources.append(("two_tower", two_tower, args.weight_two_tower))
    if args.sasrec:
        sasrec = json.loads(Path(args.sasrec).read_text())
        sources.append(("sasrec", sasrec, args.weight_sasrec))

    users = set().union(*[data.keys() for _, data, _ in sources])
    blended: Dict[str, List[str]] = {}

    for uid in users:
        scores: Dict[str, float] = {}
        for _, data, weight in sources:
            if weight <= 0.0 or uid not in data:
                continue
            for item, score in score_list(data[uid][: args.top_k], weight).items():
                scores[item] = scores.get(item, 0.0) + score
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: args.top_k]
        blended[uid] = [item for item, _ in ranked]

    Path(args.output).write_text(json.dumps(blended))
    print(f"Saved blended recommendations for {len(blended)} users to {args.output}.")


if __name__ == "__main__":
    main()
