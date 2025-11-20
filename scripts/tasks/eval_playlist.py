#!/usr/bin/env python3
"""Evaluate playlist continuation (MPD/LastFM) metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recommendations", type=str, required=True)
    parser.add_argument("--ground-truth", type=str, required=True)
    parser.add_argument("--k", type=int, default=500)
    return parser.parse_args()


def r_precision(rec: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    top = rec[: len(relevant)]
    hits = sum(1 for item in top if item in relevant)
    return hits / len(relevant)


def ndcg(rec: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for idx, item in enumerate(rec[:k], start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(idx + 1)
    ideal = min(len(relevant), k)
    if ideal == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal + 1))
    return dcg / idcg


def clicks(rec: list[str], relevant: set[str], k: int) -> float:
    """Clicks metric used in RecSys 2018: number of blocks of 10 inspected until first hit."""
    for idx, item in enumerate(rec[:k]):
        if item in relevant:
            return idx // 10
    return k // 10


def main() -> None:
    args = parse_args()
    recs = json.loads(Path(args.recommendations).read_text())
    gt = json.loads(Path(args.ground_truth).read_text())
    rp, ndcgs, clk = [], [], []
    for user, items in recs.items():
        relevant = set(gt.get(user, []))
        rp.append(r_precision(items, relevant))
        ndcgs.append(ndcg(items, relevant, args.k))
        clk.append(clicks(items, relevant, args.k))
    print(f"R-Precision: {np.mean(rp):.4f}")
    print(f"NDCG@{args.k}: {np.mean(ndcgs):.4f}")
    print(f"Clicks: {np.mean(clk):.2f}")


if __name__ == "__main__":
    main()
