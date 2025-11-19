# Tune2Stream Architecture Overview

## Goals
- Support the project milestones from the proposal: ingestion, cross-linking, modeling, fairness-aware reranking, and evaluation.
- Keep data processing, modeling, and evaluation modules decoupled for experimentation.
- Provide scripts and configs for reproducible pipelines.

## Top-Level Layout
```
├── configs/               # YAML configs describing experiments and data paths
├── data/                  # Storage placeholder (ignored via .gitignore)
│   ├── raw/
│   ├── interim/
│   └── processed/
├── docs/                  # Proposal text, architecture notes, reports
├── notebooks/             # Exploratory analysis and prototype notebooks
├── scripts/               # Entry points for CLI workflow
├── src/
│   └── tune2stream/
│       ├── config.py
│       ├── data/
│       ├── features/
│       ├── linking/
│       ├── graph/
│       ├── models/
│       ├── training/
│       ├── evaluation/
│       ├── knowledge/
│       └── utils/
└── tests/                 # Unit/integration tests (pytest)
```

## Module Responsibilities

### `tune2stream.config`
- Resolve configuration from YAML files and environment variables.
- Provide dataclass-based schemas for data paths, training options, and evaluation toggles.

### `tune2stream.data`
- `spotify_loader.py`: Load Spotify MPD or Last.fm exports, normalize track/user schema.
- `movielens_loader.py`: Load MovieLens (1M/20M) ratings, enrich with IMDb/TMDb metadata.
- `sessionizer.py`: Sessionize listening and viewing histories with configurable thresholds.
- `splitter.py`: Temporal train/validation/test splits.
- `cleaning.py`: Shared utilities to normalize identifiers, sanitize text fields, drop invalid timestamps, and deduplicate records before downstream processing.

### `tune2stream.features`
- `text_features.py`: Build TF-IDF/BM25 features for metadata fields.
- `embeddings.py`: Hooks to import pretrained audio/text embeddings.

### `tune2stream.graph`
- `graph_builder.py`: Construct heterogeneous graph (users, artists, tracks, movies, genres, soundtracks) from processed data.
- `gnn_encoder.py`: Train GraphSAGE/GAT encoders to derive cross-domain embeddings.
- `samplers.py`: Mini-batch neighborhood sampling utilities for large graphs.

### `tune2stream.linking`
- `cross_domain_linker.py`: Generate artist↔movie candidate pairs using metadata heuristics (soundtrack keywords, shared names, genres).
- `confidence.py`: Compute confidence scores per pair.
- `kg_rag.py`: Retrieve subgraphs/evidence from the knowledge graph and summarize signals for link justification.

### `tune2stream.knowledge`
- `kg_store.py`: Persist, index, and query the constructed knowledge graph triples.
- `rag_pipeline.py`: Retrieval-augmented generation/explanation layer that feeds candidate pairs and produces human-readable rationales.

### `tune2stream.models`
- `baselines/`: Popularity, ItemKNN, TF-IDF similarity models.
- `towers/`: Two-tower retrieval architecture (session tower + movie tower) trained with InfoNCE/BPR.
- `sequential/`: SASRec/GRU sequential encoders for session modeling.

### `tune2stream.training`
- Reusable training loop abstractions, negative sampling utilities, early stopping, checkpointing.

### `tune2stream.evaluation`
- Metrics for recall/ndcg/map, diversity, coverage, fairness (exposure disparity, calibration).
- Reranking utilities (MMR, exposure penalties) with pluggable hooks.

### `tune2stream.utils`
- Logging helpers, reproducibility seeds, distributed utilities.

### `scripts`
- `download_data.py`: Fetch and stage data (Spotify MPD, Last.fm, MovieLens, IMDb/TMDb).
- `build_sessions.py`: Run ingestion + sessionization + splitting.
- `train_baseline.py`: Train baseline models and log metrics.
- `train_two_tower.py`: Train two-tower model with cross-domain alignment.
- `evaluate.py`: Run evaluation suite and fairness reranking.

## Data Flow
1. **Ingestion**: `scripts/download_data.py` populates `data/raw`. Loaders convert to canonical schema and cache to `data/interim`.
2. **Sessionization**: `sessionizer.py` aggregates events to session records stored in parquet under `data/processed/sessions`.
3. **Knowledge Graph Construction**: `graph_builder.py` and `kg_store.py` materialize entities/relations to `data/interim/graph`, ready for GNN training and KG-RAG retrieval.
4. **Feature Building**: Metadata, graph, and embedding features saved to `data/processed/features`. GNN-derived embeddings feed towers/sequential models.
5. **Model Training**: Config-driven scripts instantiate models via factories, train, and persist checkpoints to `data/processed/models`.
6. **Evaluation & Reranking**: Evaluate retrieval metrics, re-rank with fairness module and KG-RAG justifications, and log outputs to `docs/reports`.

## Immediate Next Steps
- Implement configuration loader and data ingestion scaffolds.
- Create baseline popularity and ItemKNN prototypes with placeholder data adapters.
- Stub evaluation metrics API for recall@k / ndcg@k.
- Prototype graph construction + GNN embedding pipeline.
- Implement KG-RAG evidence retrieval for candidate justification.
