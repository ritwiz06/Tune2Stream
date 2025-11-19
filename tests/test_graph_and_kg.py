import pandas as pd
import numpy as np

from tune2stream.graph import build_hetero_graph
from tune2stream.knowledge import KnowledgeGraphStore, KGRAGPipeline
from tune2stream.linking import enrich_with_kg_evidence, generate_link_candidates


def test_build_hetero_graph_creates_nodes():
    spotify = pd.DataFrame(
        [
            {"user_id": "u1", "track_id": "t1", "artist_id": "a1"},
        ]
    )
    movies = pd.DataFrame(
        [
            {"user_id": "u2", "movie_id": "m1", "genres": "Drama|Music"},
        ]
    )
    links = pd.DataFrame(
        [
            {"artist_id": "a1", "movie_id": "m1", "confidence": 0.8, "reason": "seed"},
        ]
    )

    graph = build_hetero_graph(spotify, movies, links)
    assert graph.number_of_nodes() >= 5
    assert graph.has_edge("a1", "m1")


def test_kg_rag_enrichment_adds_summary():
    store = KnowledgeGraphStore()
    store.add_triples(
        [
            ("a1", "related_to", "m1"),
            ("m1", "features", "a1"),
        ]
    )
    pipeline = KGRAGPipeline(store, hops=1)
    candidates = pd.DataFrame([
        {"artist_id": "a1", "movie_id": "m1", "reason": "seed"}
    ])
    enriched = enrich_with_kg_evidence(candidates, pipeline)
    assert "evidence_summary" in enriched.columns
    assert enriched.loc[0, "evidence_summary"]


def test_generate_link_candidates_uses_gnn_similarity():
    artists = pd.DataFrame([{"artist_id": "a1", "artist_name": "Test Artist"}])
    movies = pd.DataFrame([{"movie_id": "m1", "title": "Test Artist Documentary", "genres": "Documentary"}])
    embeddings = {"a1": np.array([1.0, 0.0]), "m1": np.array([1.0, 0.0])}
    candidates = generate_link_candidates(
        artists,
        movies,
        artist_graph_embeddings=embeddings,
        movie_graph_embeddings=embeddings,
        embedding_similarity_threshold=0.1,
    )
    assert not candidates.empty
    assert any("gnn-sim" in reason for reason in candidates["reason"])
