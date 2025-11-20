<div align="center">

# Tune2Stream

Cross-domain recommendation playground: use music listening histories (Spotify MPD, Last.fm, Amazon Digital Music) to generate video suggestions (MovieLens + IMDb/TMDb metadata) – with sequential models, two-tower retrieval, KG-aware reranking, and a Streamlit demo.

</div>

---

## 1. Project Overview

| Pillar | Highlights |
| --- | --- |
| **Data** | Spotify MPD + Last.fm (music sessions), MovieLens 20M + IMDb/TMDb (movies), Amazon Digital Music & Movies/TV reviews (text + implicit signals) |
| **Models** | Popularity/ItemKNN/ALS baselines, SASRec for sequences, cross-domain two-tower (music+Amazon ↔ movie text), TF-IDF content ranker, hybrid blender, MMR + long-tail reranker |
| **Explainability** | Cross-domain link table + knowledge graph groundwork for KG-RAG justifications |
| **Demo** | Streamlit app (`streamlit run app.py`) that lets users log in, choose favorite songs/movies, and receive cross-domain recs with posters/labels |

For architecture diagrams, see `docs/architecture.md`. For a chronological list of every command + metrics, see `docs/performance_readme.md` (also mirrored in `logs/progress.log`).

---

## 2. Data Sources & Outputs

| Source | Files | Output Artifacts |
| --- | --- | --- |
| Spotify MPD / Last.fm | `data/processed_large/spotify_sessions.parquet`, `data/lastfm/...` | `music_interactions.parquet`, `music_sessions.parquet`, `track_metadata.parquet` |
| MovieLens + IMDb/TMDb | `data/raw/movielens/...`, `data/processed_large/movie_metadata.parquet` | `sessions.parquet`, `movie_metadata.parquet`, `movie_popularity.json` |
| Amazon reviews | `data/Amazon/*.jsonl` | `amazon_interactions.parquet`, `amazon_items.parquet`, `amazon_*_tfidf.npz` |
| Cross-domain schema | track/movie/amazon metadata + link heuristics | `items_master.parquet`, `item_links.parquet` |

Use the ingestion scripts to rebuild these artifacts (see Section 4).

---

## 3. Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Environment variables:
- `TMDB_API_KEY` – required for `scripts/tasks/build_metadata.py` if you want real posters.
- Spotify Web API creds (optional) – for album art via `scripts/tasks/build_track_metadata.py`.

---

## 4. Key Scripts

| Stage | Command |
| --- | --- |
| **Last.fm ingestion** | `PYTHONPATH=src python3 scripts/tasks/ingest_lastfm.py --lastfm data/lastfm/train.gz.parquet --spotify data/processed_large/spotify_sessions.parquet --output-interactions data/processed_large/music_interactions.parquet --output-sessions data/processed_large/music_sessions.parquet --chunk-size 50000 --session-gap-minutes 30` |
| **Amazon ingestion** | `PYTHONPATH=src python3 scripts/tasks/ingest_amazon.py --music-data data/Amazon/Digital_Music.jsonl --movie-data data/Amazon/Movies_and_TV.jsonl --output-interactions data/processed_large/amazon_interactions.parquet --output-meta data/processed_large/amazon_items.parquet --output-tfidf-music data/processed_large/amazon_music_tfidf.npz --output-tfidf-movie data/processed_large/amazon_movie_tfidf.npz --max-features 40000 --max-rows 200000` |
| **Cross-domain schema** | `PYTHONPATH=src python3 scripts/tasks/build_cross_domain_schema.py --music-meta data/processed_large/track_metadata.parquet --movie-meta data/processed_large/movie_metadata.parquet --amazon-meta data/processed_large/amazon_items.parquet --max-music-links 2000 --max-movie-links 500 --output-items data/processed_large/items_master.parquet --output-links data/processed_large/item_links.parquet` |
| **Sentence-BERT embeddings** | `PYTHONPATH=src python3 scripts/tasks/build_text_embeddings.py --input data/processed_large/movie_metadata.parquet --text-columns title genres overview --id-column movie_id --output data/processed_large/movie_sbert_embeddings.npz` *(repeat for track metadata)* |
| **ALS baseline** | `PYTHONPATH=src python3 scripts/tasks/train_recommender.py --sessions data/processed_large/sessions.parquet --output data/processed_large/recs_als_f64_r001_i20.json --factors 64 --regularization 0.01 --iterations 20 --top-k 150` |
| **SASRec (MovieLens)** | `PYTHONPATH=src python3 scripts/train_sasrec.py --sessions data/processed_large/sessions.parquet --output data/processed_large/recs_sasrec.json --num-epochs 4 --embedding-dim 96 --max-seq-len 200 --max-train-users 20000 --batch-size 256` *(adjust as GPUs/CPUs allow)* |
| **Two-tower cross-domain** | `PYTHONPATH=src python3 scripts/train_two_tower.py --sessions data/processed_large/sessions.parquet --spotify-sessions data/processed_large/music_sessions.parquet --amazon-interactions data/processed_large/amazon_interactions.parquet --movie-metadata data/processed_large/movie_metadata.parquet --output data/processed_large/recs_two_tower_cross.json --epochs 3 --batch-size 1024 --learning-rate 0.002 --max-train-samples 80000 --max-user-count 10000 --top-k 120` |
| **Hybrid blending** | `PYTHONPATH=src python3 scripts/tasks/blend_recs.py --als data/processed_large/recs_als_f64_r001_i20.json --knn data/processed_large/recs_knn.json --two-tower data/processed_large/recs_two_tower_cross.json --sasrec data/processed_large/recs_sasrec.json --weight-als 0.3 --weight-two-tower 0.4 --weight-sasrec 0.2 --top-k 150 --output data/processed_large/recs_hybrid_all.json` |
| **MMR + tail rerank** | `PYTHONPATH=src python3 scripts/tasks/rerank_mmr.py --input data/processed_large/recs_hybrid_all.json --movie-metadata data/processed_large/movie_metadata.parquet --popularity data/processed_large/movie_popularity.json --alpha 0.75 --tail-boost 0.1 --candidate-top-k 80 --top-k 80 --output data/processed_large/recs_hybrid_mmr.json` *(supports `--max-users` for chunked execution)* |
| **Evaluation** | `PYTHONPATH=src python3 scripts/evaluate.py --config configs/eval.yaml --recommendations <recs.json> --ground-truth data/processed_large/ground_truth.json` |

All command invocations should be mirrored into `logs/command_history.log` (+ metrics into `logs/progress.log`).

---

## 5. Current Metrics Snapshot

| Model / Step | recall@10 | ndcg@10 | Notes |
| --- | --- | --- | --- |
| ALS (f=64,r=0.01,iters=20) | **0.0019** | **0.0131** | Best ALS config so far |
| ALS (f=128,r=0.02,iters=30) | 0.0018 | 0.0126 | Slight regression |
| SASRec (2 epochs, emb=64, 2k users) | 0.0009 | 0.0081 | Needs larger user coverage |
| Two-tower cross-domain (10k users) | 0.0001 | 0.0018 | First pass with Last.fm + Amazon text |
| Two-tower + LSA embeddings (12k users) | 0.0003 | 0.0030 | Uses TF-IDF + SVD document embeddings |
| Two-tower + LSA + contrastive (15k users) | 0.0003 | 0.0028 | Adds link-aware MSE loss (music↔movie) |
| Hybrid blend (ALS+KNN+two-tower+SASRec) | 0.0011 | 0.0092 | Before reranking |
| MMR rerank (5k user chunk) | 0.0009 | 0.0090 | Gains diversity; need full-user pass |

**Expanded metrics for the hybrid blend (@k=10, `scripts/evaluate.py`)**
- `hitrate@10`: 0.0314
- `mrr@10`: 0.0181
- `map@10`: 0.0053
- `r_precision`: 0.0042

**Future targets (after scaling to full datasets + richer embeddings)**
- `recall@10`: 0.15–0.20
- `ndcg@10`: 0.08–0.12
- `hitrate@10`: 0.40+
- Diversity metrics (coverage@10 ≥ 0.30, Gini ≤ 0.3) once Sentence-BERT embeddings and InfoNCE training are active.

**Research benchmarks for comparison**
- **SASRec (Kang & McAuley, 2018)** on MovieLens-1M reports `HR@10 ≈ 0.45`, `NDCG@10 ≈ 0.28`. On larger datasets (e.g., Netflix Prize), recall often sits in the 0.30–0.40 range after extensive tuning.
- **Two-tower / cross-domain models (e.g., Xie et al., “Contrastive Cross-domain Recommendation”, KDD’22)** typically report `recall@10 ≈ 0.20–0.25` on matching tasks, with NDCG around 0.10–0.15.
- **Playlist continuation baselines (Spotify/MPD, Last.fm)** often achieve `R-precision ≈ 0.20` and `MAP@10 ≈ 0.10–0.15`.

**Goal:** match or exceed these baselines by scaling training to the full datasets, integrating Sentence-BERT embeddings, and adding InfoNCE losses + advanced reranking. The future targets above reflect these published ranges (e.g., recall@10 in the high teens to low 0.20s), demonstrating the trajectory toward research-grade performance.



Full history (with timestamps + commands) lives in `docs/performance_readme.md`.

---

## 6. Streamlit Demo

```bash
streamlit run app.py
```

- Choose “Music → Movies”, “Movies → Music”, or “Cross-mode”.
- Select favorites (pop-up multiselect).
- Receive recommendations with posters, genre tags, and optional KG explanations.
- Demo credentials: `demo_user` / `demo123`. Sessions are logged to `logs/command_history.log`.

---

## 7. Roadmap

1. **Scale SASRec** – more users, dropout, transformer depth, early stopping.
2. **Contrastive two-tower** – InfoNCE loss on `item_links.parquet`, negative sampling improvements, temperature scaling.
3. **Music/Amazon-only baselines** – SASRec or SLIM per domain to seed hybrid.
4. **Full reranking coverage** – run `rerank_mmr.py` in chunks or accelerate similarity computation.
5. **KG-RAG + explanations** – integrate knowledge graph evidence into re-ranking and Streamlit UI.

PRs welcome! Track every run in `logs/progress.log` so the presentation and README stay synced.

---

## 8. Presentation Structure Guide

To align your final presentation with the report expectations, cover the following sections:

1. **Title & Authors** – Project name and team members.
2. **Introduction** – Problem summary, prior work, motivation, methods overview, and key contributions/results.
3. **Problem Description** – Detailed statement of the challenge you address (cross-domain music → movie recommendations, data sources, constraints).
4. **Methodology** – Detailed description of models/pipelines: ingestion, two-tower/SASRec architectures, embeddings, reranking, etc.
5. **Results & Analysis** – Showcase metrics (recall/ndcg plus HR, MAP, coverage, Gini, etc.), qualitative observations, ablations.
6. **Conclusions & Future Work** – Summarize main contributions/lessons and list concrete follow-up directions (e.g., richer embeddings, InfoNCE loss, full-stream reranking).

This structure mirrors the final report minus references, ensuring the presentation highlights all critical components.
