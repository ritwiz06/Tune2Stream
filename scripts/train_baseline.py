#!/usr/bin/env python3
"""Train baseline recommenders."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tune2stream.config import load_config
from tune2stream.models import ItemKNNSimilarity, PopularityBaseline
from tune2stream.utils import seed_everything, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/baseline_pop.yaml")
    parser.add_argument("--sessions", type=str, default="data/processed/sessions.parquet")
    parser.add_argument("--model-dir", type=str, default="data/processed/models")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = load_config(Path(args.config))
    seed_everything(cfg.training.seed)

    sessions_path = Path(args.sessions)
    if not sessions_path.exists():
        raise FileNotFoundError(f"Session file not found: {sessions_path}")
    sessions = pd.read_parquet(sessions_path)

    pop_model = PopularityBaseline()
    pop_model.fit(sessions, item_col="movie_id")
    knn_model = ItemKNNSimilarity()
    knn_model.fit(sessions, user_col="user_id", item_col="movie_id")

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    # TODO: persist trained models (e.g., via pickle) once ready.
    print("Trained baseline models (persistence not yet implemented).")


if __name__ == "__main__":
    main()
