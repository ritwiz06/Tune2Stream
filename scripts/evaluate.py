#!/usr/bin/env python3
"""Evaluate recommendation results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np

from tune2stream.config import load_config
from tune2stream.evaluation import compute_ranking_metrics, exposure_disparity
from tune2stream.utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--recommendations", type=str, required=True, help="JSON file with user->items list")
    parser.add_argument("--ground-truth", type=str, required=True, help="JSON file with user->relevant items")
    parser.add_argument("--group-map", type=str, default=None, help="Optional JSON map of item->group")
    parser.add_argument("--catalog-size", type=int, default=None, help="Optional catalog size for coverage")
    parser.add_argument("--item-embeddings", type=str, default=None, help="Optional npz file with item embeddings")
    parser.add_argument("--popularity", type=str, default=None, help="Optional JSON map item->playcounts for gini/tail metrics")
    parser.add_argument("--tail-threshold", type=int, default=None, help="Popularity cutoff for long-tail HR")
    parser.add_argument("--log-output", type=str, default=None, help="Optional path to dump metrics JSON")
    parser.add_argument("--run-config", type=str, default=None, help="Optional JSON/YAML with model hyperparams for logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = load_config(Path(args.config))

    recommendations = json.loads(Path(args.recommendations).read_text())
    ground_truth_raw = json.loads(Path(args.ground_truth).read_text())
    ground_truth = {int(k): set(v) for k, v in ground_truth_raw.items()}

    item_embeddings = None
    if args.item_embeddings:
        import numpy as np

        emb_data = np.load(args.item_embeddings)
        ids = emb_data["ids"]
        embeddings = emb_data["embeddings"]
        item_embeddings = {int(i): emb for i, emb in zip(ids, embeddings)}

    popularity = json.loads(Path(args.popularity).read_text()) if args.popularity else None

    ks = ()
    if hasattr(cfg, "evaluation") and hasattr(cfg.evaluation, "top_k"):
        ks = tuple(cfg.evaluation.top_k)
    elif hasattr(cfg, "evaluation") and hasattr(cfg.evaluation, "k"):
        ks = tuple(cfg.evaluation.k)
    else:
        ks = (10,)

    metrics = compute_ranking_metrics(
        {int(k): v for k, v in recommendations.items()},
        ground_truth,
        ks=ks,
        catalog_size=args.catalog_size,
        item_embeddings=item_embeddings,
        popularity=popularity,
        tail_popularity_threshold=args.tail_threshold,
    )
    print("Ranking metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    if args.group_map:
        group_map = json.loads(Path(args.group_map).read_text())
        disparity = exposure_disparity({int(k): v for k, v in recommendations.items()}, {int(k): v for k, v in group_map.items()})
        print(f"Exposure disparity: {disparity:.4f}")

    if args.log_output:
        log_data = {
            "metrics": metrics,
            "config": cfg.to_dict() if hasattr(cfg, "to_dict") else getattr(cfg, "__dict__", {}),
        }
        if args.run_config:
            log_data["run_overrides"] = json.loads(Path(args.run_config).read_text())
        Path(args.log_output).write_text(json.dumps(log_data, indent=2))
        print(f"Logged metrics to {args.log_output}")


if __name__ == "__main__":
    main()
