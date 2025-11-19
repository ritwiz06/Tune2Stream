#!/usr/bin/env python3
"""Build cleaned sessions for Spotify and MovieLens datasets."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from tune2stream.config import load_config
from tune2stream.data import (
    Sessionizer,
    clean_movielens_events,
    clean_spotify_events,
    load_movielens_events,
    load_spotify_sessions,
    temporal_split,
)
from tune2stream.utils import seed_everything, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/data_ingest.yaml", help="Path to YAML config")
    parser.add_argument("--output", type=str, default="data/processed/sessions.parquet", help="Combined session parquet path")
    parser.add_argument("--spotify-output", type=str, default="data/processed/spotify_sessions.parquet", help="Optional per-domain output")
    parser.add_argument("--movie-output", type=str, default="data/processed/movie_sessions.parquet", help="Optional per-domain output")
    parser.add_argument("--max-spotify-files", type=int, default=None, help="Optional limit on number of Spotify files to ingest (for faster debugging)")
    parser.add_argument("--spotify-start", type=int, default=0, help="Start offset when iterating Spotify files (for chunked processing)")
    parser.add_argument("--log-interval", type=int, default=50, help="Log progress every N Spotify files")
    return parser.parse_args()


def _log_frame(logger: logging.Logger, label: str, frame: pd.DataFrame) -> None:
    logger.info("%s rows=%d unique_users=%d", label, len(frame), frame["user_id"].nunique() if "user_id" in frame else 0)


def main() -> None:
    args = parse_args()
    setup_logging()
    logger = logging.getLogger("tune2stream.build_sessions")

    cfg = load_config(Path(args.config))
    seed_everything(cfg.training.seed)

    spotify_raw_path = Path(cfg.data.raw_dir) / "spotify"
    movie_raw_path = Path(cfg.data.raw_dir) / "movielens"
    logger.info("Loading Spotify data from %s (max_files=%s)", spotify_raw_path, args.max_spotify_files)
    spotify_events = load_spotify_sessions(
        spotify_raw_path,
        max_files=args.max_spotify_files,
        log_interval=args.log_interval,
        logger=logger,
        start_offset=args.spotify_start,
    )
    _log_frame(logger, "spotify_events_clean", spotify_events)

    logger.info("Loading MovieLens data from %s", movie_raw_path)
    movie_events = load_movielens_events(movie_raw_path)
    _log_frame(logger, "movie_events_clean", movie_events)

    sessionizer = Sessionizer.from_minutes(cfg.data.session_max_gap_minutes, cfg.data.min_session_length)

    logger.info("Sessionizing Spotify interactions")
    spotify_sessions = sessionizer.run(spotify_events)
    _log_frame(logger, "spotify_sessions", spotify_sessions)

    logger.info("Sessionizing MovieLens interactions")
    movie_sessions = sessionizer.run(movie_events)
    _log_frame(logger, "movie_sessions", movie_sessions)

    logger.info("Splitting MovieLens sessions into train/val/test")
    train, val, test = temporal_split(movie_sessions)
    _log_frame(logger, "train", train)
    _log_frame(logger, "val", val)
    _log_frame(logger, "test", test)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing combined sessions to %s", output_path)
    combined = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    combined.to_parquet(output_path, index=False)

    spotify_out = Path(args.spotify_output)
    spotify_out.parent.mkdir(parents=True, exist_ok=True)
    spotify_sessions.to_parquet(spotify_out, index=False)
    logger.info("Wrote Spotify sessions to %s", spotify_out)

    movie_out = Path(args.movie_output)
    movie_out.parent.mkdir(parents=True, exist_ok=True)
    movie_sessions.to_parquet(movie_out, index=False)
    logger.info("Wrote MovieLens sessions to %s", movie_out)

    logger.info("Session build complete")


if __name__ == "__main__":
    main()
