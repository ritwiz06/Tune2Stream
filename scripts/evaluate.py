#!/usr/bin/env python3
"""Evaluate recommendation results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tune2stream.config import load_config
from tune2stream.evaluation import compute_ranking_metrics, exposure_disparity, mmr_rerank
from tune2stream.utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--recommendations", type=str, required=True, help="JSON file with user->items list")
    parser.add_argument("--ground-truth", type=str, required=True, help="JSON file with user->relevant items")
    parser.add_argument("--group-map", type=str, default=None, help="Optional JSON map of item->group")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = load_config(Path(args.config))

    recommendations = json.loads(Path(args.recommendations).read_text())
    ground_truth_raw = json.loads(Path(args.ground_truth).read_text())
    ground_truth = {int(k): set(v) for k, v in ground_truth_raw.items()}

    metrics = compute_ranking_metrics({int(k): v for k, v in recommendations.items()}, ground_truth)
    print("Ranking metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    if args.group_map:
        group_map = json.loads(Path(args.group_map).read_text())
        disparity = exposure_disparity({int(k): v for k, v in recommendations.items()}, {int(k): v for k, v in group_map.items()})
        print(f"Exposure disparity: {disparity:.4f}")


if __name__ == "__main__":
    main()
