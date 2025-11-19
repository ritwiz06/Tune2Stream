#!/usr/bin/env python3
"""Build heterogeneous knowledge graph and export adjacency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tune2stream.config import load_config
from tune2stream.graph import build_hetero_graph
from tune2stream.linking import generate_link_candidates
from tune2stream.utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/data_ingest.yaml")
    parser.add_argument("--spotify", type=str, default="data/processed/spotify_sessions.parquet")
    parser.add_argument("--movies", type=str, default="data/processed/movie_events.parquet")
    parser.add_argument("--links", type=str, default="data/processed/link_candidates.parquet")
    parser.add_argument("--output", type=str, default="data/interim/graph/graph.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = load_config(Path(args.config))

    spotify_path = Path(args.spotify)
    movie_path = Path(args.movies)
    link_path = Path(args.links)

    spotify_events = pd.read_parquet(spotify_path) if spotify_path.exists() else pd.DataFrame()
    movie_events = pd.read_parquet(movie_path) if movie_path.exists() else pd.DataFrame()
    link_candidates = pd.read_parquet(link_path) if link_path.exists() else pd.DataFrame()

    graph = build_hetero_graph(spotify_events, movie_events, link_candidates)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        "nodes": [{"id": node, **data} for node, data in graph.nodes(data=True)],
        "edges": [
            {"source": u, "target": v, **data}
            for u, v, data in graph.edges(data=True)
        ],
    }
    output_path.write_text(json.dumps(serialized, indent=2))
    print(f"Persisted graph with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges to {output_path}")


if __name__ == "__main__":
    main()
