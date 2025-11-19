"""Utilities to construct the heterogeneous entertainment knowledge graph."""
from __future__ import annotations

from typing import Iterable
from types import SimpleNamespace

try:
    import networkx as nx
except ImportError:  # pragma: no cover - fallback when networkx unavailable
    class _SimpleMultiDiGraph:
        def __init__(self) -> None:
            self._nodes = {}
            self._edges = []

        def add_node(self, node, **attrs):
            if node not in self._nodes:
                self._nodes[node] = {}
            self._nodes[node].update(attrs)

        def add_edge(self, source, target, **attrs):
            self._edges.append((source, target, attrs))

        def nodes(self, data=False):
            if data:
                return [(node, attrs) for node, attrs in self._nodes.items()]
            return list(self._nodes.keys())

        def edges(self, data=False):
            if data:
                return self._edges[:]
            return [(u, v) for u, v, _ in self._edges]

        def number_of_nodes(self):
            return len(self._nodes)

        def number_of_edges(self):
            return len(self._edges)

        def has_edge(self, u, v):
            return any(edge_u == u and edge_v == v for edge_u, edge_v, _ in self._edges)

    nx = SimpleNamespace(MultiDiGraph=_SimpleMultiDiGraph)  # type: ignore

import pandas as pd

NODE_TYPES = {
    "user_id": "user",
    "artist_id": "artist",
    "track_id": "track",
    "movie_id": "movie",
    "genre": "genre",
}


def _add_nodes(graph: nx.MultiDiGraph, ids: Iterable, node_type: str) -> None:
    for node_id in ids:
        if pd.isna(node_id):
            continue
        graph.add_node(node_id, type=node_type)


def build_hetero_graph(
    spotify_events: pd.DataFrame,
    movie_events: pd.DataFrame,
    link_pairs: pd.DataFrame,
) -> nx.MultiDiGraph:
    """Construct a heterogeneous graph linking users, artists, tracks, movies, and genres."""
    graph = nx.MultiDiGraph()

    if not spotify_events.empty:
        _add_nodes(graph, spotify_events.get("user_id", []).unique(), NODE_TYPES["user_id"])
        _add_nodes(graph, spotify_events.get("artist_id", []).unique(), NODE_TYPES["artist_id"])
        _add_nodes(graph, spotify_events.get("track_id", []).unique(), NODE_TYPES["track_id"])
        for _, row in spotify_events.iterrows():
            user = row.get("user_id")
            track = row.get("track_id")
            artist = row.get("artist_id")
            if pd.notna(user) and pd.notna(track):
                graph.add_edge(user, track, relation="listened")
            if pd.notna(track) and pd.notna(artist):
                graph.add_edge(track, artist, relation="performed_by")

    if not movie_events.empty:
        _add_nodes(graph, movie_events.get("user_id", []).unique(), NODE_TYPES["user_id"])
        _add_nodes(graph, movie_events.get("movie_id", []).unique(), NODE_TYPES["movie_id"])
        if "genres" in movie_events:
            movie_events = movie_events.copy()
            movie_events["genres"] = movie_events["genres"].fillna("").astype(str)
        for _, row in movie_events.iterrows():
            user = row.get("user_id")
            movie = row.get("movie_id")
            if pd.notna(user) and pd.notna(movie):
                graph.add_edge(user, movie, relation="watched")
            for genre in str(row.get("genres", "")).split("|"):
                genre = genre.strip()
                if not genre:
                    continue
                graph.add_node(genre, type=NODE_TYPES["genre"])
                graph.add_edge(movie, genre, relation="has_genre")

    if not link_pairs.empty:
        for _, row in link_pairs.iterrows():
            artist = row.get("artist_id")
            movie = row.get("movie_id")
            confidence = row.get("confidence", 0.0)
            reason = row.get("reason", "candidate")
            if pd.notna(artist) and pd.notna(movie):
                graph.add_edge(artist, movie, relation="cross_domain", confidence=float(confidence), reason=reason)

    return graph
