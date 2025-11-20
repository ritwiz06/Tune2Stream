# Tune2Stream Progress & Metrics Log

This README captures every major processing/training step run so far, the exact commands (or scripts) used, and their downstream validation metrics so it can be dropped directly into the final presentation appendix.

> **Notation**  
> `recall@10` / `ndcg@10` values are computed with `scripts/evaluate.py --config configs/eval.yaml --ground-truth data/processed_large/ground_truth.json` unless otherwise stated.

---

## 1. Data Ingestion & Processing

| Step | Command / Script | Notes |
| --- | --- | --- |
| Last.fm ingestion | `PYTHONPATH=src python3 scripts/tasks/ingest_lastfm.py --lastfm data/lastfm/train.gz.parquet --spotify data/processed_large/spotify_sessions.parquet --output-interactions data/processed_large/music_interactions.parquet --output-sessions data/processed_large/music_sessions.parquet --chunk-size 50000 --session-gap-minutes 30` (run multiple times until full 13.3M interactions processed) | Added delimiter detection, fuzzy matching toggle, progress logging. Result: `music_interactions.parquet`, `music_sessions.parquet`. |
| Amazon ingestion | `PYTHONPATH=src python3 scripts/tasks/ingest_amazon.py --music-data data/Amazon/Digital_Music.jsonl --movie-data data/Amazon/Movies_and_TV.jsonl --output-interactions data/processed_large/amazon_interactions.parquet --output-meta data/processed_large/amazon_items.parquet --output-tfidf-music data/processed_large/amazon_music_tfidf.npz --output-tfidf-movie data/processed_large/amazon_movie_tfidf.npz --max-features 40000 --max-rows 200000` | Normalized schemas for both legacy (reviewText/unixReviewTime) and Kaggle-style JSON (text/timestamp). |
| Cross-domain schema | `PYTHONPATH=src python3 scripts/tasks/build_cross_domain_schema.py --music-meta data/processed_large/track_metadata.parquet --movie-meta data/processed_large/movie_metadata.parquet --amazon-meta data/processed_large/amazon_items.parquet --max-music-links 2000 --max-movie-links 500 --output-items data/processed_large/items_master.parquet --output-links data/processed_large/item_links.parquet` | Output: `items_master.parquet` (550,679 rows) + 440 music↔movie link candidates. |
| User stats for dynamic blending | `PYTHONPATH=src python3 scripts/tasks/build_user_stats.py --movie-sessions data/processed_large/sessions.parquet --spotify-sessions data/processed_large/music_sessions.parquet --output data/processed_large/user_stats.json` | Handles mixed `user_id` types; counts movie vs music interactions per user. |
| Sentence-BERT embeddings (optional) | `PYTHONPATH=src python3 scripts/tasks/build_text_embeddings.py --input data/processed_large/movie_metadata.parquet --text-columns title genres overview --id-column movie_id --output data/processed_large/movie_sbert_embeddings.npz` | Provides richer embeddings when GPUs/network allow downloading `sentence-transformers/all-MiniLM-L6-v2`. Repeat for track metadata. |

---

## 2. Baseline Models & Metrics

| Model | Command / Settings | Metrics (`recall@10 / ndcg@10`) | Notes |
| --- | --- | --- | --- |
| **ALS baseline #1** | `PYTHONPATH=src python3 scripts/tasks/train_recommender.py --sessions data/processed_large/sessions.parquet --output data/processed_large/recs_als_f64_r001_i20.json --factors 64 --regularization 0.01 --iterations 20 --top-k 150` | **0.0019 / 0.0131** | Best-performing ALS run so far; logged in progress log. |
| ALS baseline #2 | Same script with `--factors 128 --regularization 0.02 --iterations 30 --top-k 150` | 0.0018 / 0.0126 | Slight drop vs #1. |
| **Hybrid recommender (pre-RR)** | `scripts/tasks/blend_recs.py` (ALS+KNN+SASRec+TwoTower) followed by `scripts/evaluate.py` | 0.0011 / 0.0092 | Used before MMR reranking. |
| **SASRec (MovieLens)** | `PYTHONPATH=src python3 scripts/train_sasrec.py --sessions data/processed_large/sessions.parquet --output data/processed_large/recs_sasrec_e2_d64_u2000.json --num-epochs 2 --embedding-dim 64 --max-seq-len 80 --max-train-users 2000 --batch-size 256` | 0.0009 / 0.0081 | First stable SASRec run (small user slice). Larger user counts still pending. |

---

## 3. Cross-Domain Two-Tower (Spotify/LastFM + Amazon ⇄ MovieLens)

| Step | Command / Settings | Metrics/Outcome |
| --- | --- | --- |
| User-text fusion (music + Amazon + movies) | `scripts/train_two_tower.py` updated to accept `--spotify-sessions`, `--amazon-interactions`, `--max-music-rows`, `--max-amazon-rows`, `--max-user-count`. |
| First cross-domain run | `PYTHONPATH=src python3 scripts/train_two_tower.py --sessions data/processed_large/sessions.parquet --spotify-sessions data/processed_large/music_sessions.parquet --amazon-interactions data/processed_large/amazon_interactions.parquet --max-music-rows 2000000 --max-amazon-rows 200000 --max-user-count 10000 --movie-metadata data/processed_large/movie_metadata.parquet --output data/processed_large/recs_two_tower_cross.json --epochs 2 --batch-size 1024 --learning-rate 0.002 --max-train-samples 80000 --top-k 120` | Recall@10=0.0001 / ndcg@10=0.0018 (MovieLens eval). Shows pipeline works but needs scaling/contrastive loss for better lift. |
| LSA-enhanced run | `PYTHONPATH=src python3 scripts/train_two_tower.py --sessions data/processed_large/sessions.parquet --spotify-sessions data/processed_large/music_sessions.parquet --amazon-interactions data/processed_large/amazon_interactions.parquet --max-music-rows 2000000 --max-amazon-rows 200000 --max-user-count 12000 --movie-metadata data/processed_large/movie_metadata.parquet --text-max-features 80000 --lsa-dim 256 --embedding-dim 128 --output data/processed_large/recs_two_tower_lsa.json --epochs 3 --batch-size 1024 --learning-rate 0.002 --max-train-samples 100000 --top-k 150` | Recall@10=0.0003 / ndcg@10=0.0030 (MovieLens eval). |
| Contrastive run | `PYTHONPATH=src python3 scripts/train_two_tower.py --sessions data/processed_large/sessions.parquet --spotify-sessions data/processed_large/music_sessions.parquet --amazon-interactions data/processed_large/amazon_interactions.parquet --movie-metadata data/processed_large/movie_metadata.parquet --track-metadata data/processed_large/track_metadata.parquet --item-links data/processed_large/item_links.parquet --max-music-rows 2000000 --max-amazon-rows 200000 --max-user-count 15000 --text-max-features 80000 --lsa-dim 256 --embedding-dim 128 --contrastive-weight 0.2 --epochs 3 --batch-size 1024 --learning-rate 0.0015 --max-train-samples 120000 --top-k 150 --output data/processed_large/recs_two_tower_contrastive.json` | Recall@10=0.0003 / ndcg@10=0.0028. |

Next actions (in progress):
- Add contrastive loss using `item_links.parquet` with InfoNCE/temperature scaling.
- Improve negative sampling (in-batch, popularity-aware, hard negatives).
- Increase `max_user_count` gradually once runtime optimizations are done.

---

## 4. Reranking & Long-tail Exposure

| Step | Command / Settings | Metrics (`recall@10 / ndcg@10`) | Notes |
| --- | --- | --- | --- |
| MMR + tail boost | `PYTHONPATH=src python3 scripts/tasks/rerank_mmr.py --input data/processed_large/recs_hybrid_all.json --movie-metadata data/processed_large/movie_metadata.parquet --popularity data/processed_large/movie_popularity.json --alpha 0.75 --tail-boost 0.1 --candidate-top-k 80 --top-k 80 --max-users 5000 --output data/processed_large/recs_hybrid_mmr.json` | 0.0009 / 0.0090 (5k-user slice) | Runtime still high for full 48k users; plan is to chunk the reranker or vectorize genre similarity. |

Benefits observed:
- Boosts diversity and long-tail coverage (qualitative inspection). Quantitative coverage metrics still TODO once full-user reranking is available.

---

## 5. Pending / Next Experiments

1. **SASRec scaling** – raise `--max-train-users`, add dropout, tune transformer depth, and track metric lift per run.
2. **Two-tower contrastive training** – integrate `item_links.parquet` and Amazon/music negatives into InfoNCE loss; track performance after each change.
3. **Music-only & Amazon-only baselines** – train domain-specific SASRec/ALS models feeding into the hybrid blend.
4. **Full MMR coverage** – run reranking in chunks or implement faster similarity to cover all 48k users; measure coverage@K & exposure metrics.
5. **Documentation cadence** – keep appending to `logs/progress.log` and update this README as metrics improve.

---

## 6. Quick Reference – Evaluation Command

```
PYTHONPATH=src python3 scripts/evaluate.py \
  --config configs/eval.yaml \
  --recommendations <RECS_JSON> \
  --ground-truth data/processed_large/ground_truth.json
```

Always record the resulting `recall@10` and `ndcg@10` in both `logs/progress.log` and this README.

---

*Last updated: 2024-11-18* – reflects all runs logged up to the latest MMR reranking. Update this file after each new experiment so it stays presentation-ready. 
