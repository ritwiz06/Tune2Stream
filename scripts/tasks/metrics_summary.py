#!/usr/bin/env python3
"""Summarize metrics from multiple evaluation logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from prettytable import PrettyTable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("MODEL", "DATASET", "METRICS_JSON"),
        required=True,
        help="Add a row: model_name dataset metrics_log.json",
    )
    return parser.parse_args()


def load_metrics(path: str) -> Dict[str, float]:
    data = json.loads(Path(path).read_text())
    if "metrics" in data:
        return data["metrics"]
    if all(isinstance(v, (int, float)) for v in data.values()):
        return data
    raise ValueError(f"Unrecognized metrics format in {path}")


def main() -> None:
    args = parse_args()
    table = PrettyTable()
    table.field_names = [
        "Model",
        "Dataset",
        "recall@10",
        "ndcg@10",
        "HR@10",
        "MRR@10",
        "R-Prec",
        "coverage@10",
        "gini",
    ]

    for model_name, dataset, metrics_path in args.run:
        metrics = load_metrics(metrics_path)
        row = [
            model_name,
            dataset,
            f"{metrics.get('recall@10', float('nan')):.4f}" if 'recall@10' in metrics else "-",
            f"{metrics.get('ndcg@10', float('nan')):.4f}" if 'ndcg@10' in metrics else "-",
            f"{metrics.get('hitrate@10', float('nan')):.4f}" if 'hitrate@10' in metrics else "-",
            f"{metrics.get('mrr@10', float('nan')):.4f}" if 'mrr@10' in metrics else "-",
            f"{metrics.get('r_precision', float('nan')):.4f}" if 'r_precision' in metrics else "-",
            f"{metrics.get('coverage@10', float('nan')):.4f}" if 'coverage@10' in metrics else "-",
            f"{metrics.get('gini_index', float('nan')):.4f}" if 'gini_index' in metrics else "-",
        ]
        table.add_row(row)

    print(table)


if __name__ == "__main__":
    main()
