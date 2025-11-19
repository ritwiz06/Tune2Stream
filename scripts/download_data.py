#!/usr/bin/env python3
"""Download and stage datasets for Tune2Stream."""
from __future__ import annotations

import argparse
from pathlib import Path

from tune2stream.config import DataConfig, load_config
from tune2stream.utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/data_ingest.yaml", help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = load_config(Path(args.config))
    data_cfg: DataConfig = cfg.data
    for path in [data_cfg.raw_dir, data_cfg.interim_dir, data_cfg.processed_dir]:
        path.mkdir(parents=True, exist_ok=True)
        print(f"Ensured data directory exists: {path}")
    print("TODO: implement dataset downloaders for Spotify MPD, Last.fm, MovieLens, IMDb, TMDb.")


if __name__ == "__main__":
    main()
