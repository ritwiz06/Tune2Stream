#!/usr/bin/env python3
"""Compare Tune2Stream metrics against literature baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from prettytable import PrettyTable

REFERENCE = [
    {"paper": "SASRec (Kang & McAuley, 2018)", "dataset": "MovieLens-1M", "recall@10": 0.45, "ndcg@10": 0.28},
    {"paper": "NGCF (Wang et al., 2019)", "dataset": "MovieLens-1M", "recall@10": 0.42, "ndcg@10": 0.26},
    {"paper": "SimpleX (Xia et al., 2021)", "dataset": "MovieLens-20M", "recall@10": 0.25, "ndcg@10": 0.15},
    {"paper": "Contrastive Cross-Domain Rec (Xie et al., 2022)", "dataset": "Cross-domain (music→movie)", "recall@10": 0.22, "ndcg@10": 0.11},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=str, required=True, help="Our model metrics JSON (from evaluate --log-output)")
    parser.add_argument("--model-name", type=str, default="Tune2Stream hybrid")
    parser.add_argument("--dataset", type=str, default="MovieLens20M")
    return parser.parse_args()


def load_metrics(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    return data.get("metrics", data)


def main() -> None:
    args = parse_args()
    ours = load_metrics(args.metrics)
    table = PrettyTable()
    table.field_names = ["Model/Paper", "Dataset", "recall@10", "ndcg@10"]
    table.add_row([
        args.model_name,
        args.dataset,
        f"{ours.get('recall@10', float('nan')):.4f}",
        f"{ours.get('ndcg@10', float('nan')):.4f}",
    ])
    for ref in REFERENCE:
        table.add_row([
            ref["paper"],
            ref["dataset"],
            f"{ref['recall@10']:.4f}",
            f"{ref['ndcg@10']:.4f}",
        ])
    print("Comparison vs literature:")
    print(table)


if __name__ == "__main__":
    main()
