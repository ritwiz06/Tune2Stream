#!/usr/bin/env python3
"""Train a simple two-tower model combining Spotify + MovieLens features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import HashingVectorizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=str, default="data/processed_large/sessions.parquet")
    parser.add_argument("--spotify-sessions", type=str, default="data/processed_large/spotify_sessions.parquet", help="Music/Spotify/LastFM sessions parquet")
    parser.add_argument("--amazon-interactions", type=str, default=None, help="Amazon interactions parquet")
    parser.add_argument("--max-music-rows", type=int, default=None)
    parser.add_argument("--max-amazon-rows", type=int, default=None)
    parser.add_argument("--movie-metadata", type=str, default="data/processed_large/movie_metadata.parquet")
    parser.add_argument("--output", type=str, default="data/processed_large/recs_two_tower.json")
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hash-dim", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-train-samples", type=int, default=200000)
    parser.add_argument("--max-user-count", type=int, default=None, help="Optional cap on number of users for training/text building")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--top-k", type=int, default=100)
    return parser.parse_args()


def build_user_text(
    movie_sessions: pd.DataFrame,
    music_df: pd.DataFrame | None,
    amazon_df: pd.DataFrame | None,
) -> Dict[str, str]:
    parts: List[pd.Series] = []
    if music_df is not None and not music_df.empty:
        temp = music_df.copy()
        track_col = "track_id" if "track_id" in temp.columns else "item_id"
        temp["token"] = "music_" + temp[track_col].astype(str)
        music_text = temp.groupby("user_id")["token"].apply(lambda tokens: " ".join(tokens.tolist()))
        parts.append(music_text)

    if amazon_df is not None and not amazon_df.empty:
        temp = amazon_df.copy()
        temp["token"] = "amazon_" + temp["item_id"].astype(str)
        amazon_text = temp.groupby("user_id")["token"].apply(lambda tokens: " ".join(tokens.tolist()))
        parts.append(amazon_text)

    movie_df = movie_sessions.copy()
    movie_df["movie_token"] = "movie_" + movie_df["movie_id"].astype(str)
    movie_text = movie_df.groupby("user_id")["movie_token"].apply(lambda tokens: " ".join(tokens.tolist()))
    combined = movie_text
    for part in parts:
        combined = combined.combine(part, lambda a, b: (a or "") + " " + (b or ""), fill_value="")
    combined = combined[combined.str.strip().astype(bool)]
    return combined.to_dict()


def build_movie_text(metadata: pd.DataFrame) -> Dict[int, str]:
    metadata = metadata.drop_duplicates(subset=["movie_id"])
    metadata["text"] = (
        metadata["title"].fillna("")
        + " "
        + metadata["genres"].fillna("")
    )
    return dict(zip(metadata["movie_id"].astype(int), metadata["text"]))


def vectorize(text_map: Dict[int, str], vectorizer: HashingVectorizer) -> Tuple[np.ndarray, Dict[int, int]]:
    ids = list(text_map.keys())
    corpus = [text_map[i] for i in ids]
    matrix = vectorizer.transform(corpus).astype("float32").toarray()
    norms = np.linalg.norm(matrix, axis=1)
    keep = norms > 0
    matrix = matrix[keep]
    ids = [id_ for id_, flag in zip(ids, keep) if flag]
    id_to_idx = {id_: idx for idx, id_ in enumerate(ids)}
    return matrix, id_to_idx


class Tower(torch.nn.Module):
    def __init__(self, input_dim: int, embedding_dim: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, embedding_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.net(x), dim=-1, eps=1e-8)


class TwoTowerModel(torch.nn.Module):
    def __init__(self, input_dim: int, embedding_dim: int) -> None:
        super().__init__()
        self.user_tower = Tower(input_dim, embedding_dim)
        self.item_tower = Tower(input_dim, embedding_dim)

    def forward(self, user_vec: torch.Tensor, item_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.user_tower(user_vec), self.item_tower(item_vec)


def main() -> None:
    args = parse_args()
    sessions = pd.read_parquet(args.sessions)
    sessions = sessions.copy()
    sessions["user_id"] = sessions["user_id"].astype(str)
    sessions["movie_id"] = sessions["movie_id"].astype(int)
    train_sessions = sessions[sessions.get("split", "train") != "val"]
    music_df = pd.read_parquet(args.spotify_sessions)
    if args.max_music_rows:
        music_df = music_df.head(args.max_music_rows)
    music_df = music_df[["user_id", "track_id"]] if "track_id" in music_df.columns else music_df[["user_id", "item_id"]]
    music_df = music_df.copy()
    music_df["user_id"] = music_df["user_id"].astype(str)
    amazon_df = None
    if args.amazon_interactions:
        amazon_df = pd.read_parquet(args.amazon_interactions)[["user_id", "item_id", "domain"]]
        if args.max_amazon_rows:
            amazon_df = amazon_df.head(args.max_amazon_rows)
        amazon_df = amazon_df.copy()
        amazon_df["user_id"] = amazon_df["user_id"].astype(str)
    metadata = pd.read_parquet(args.movie_metadata)[["movie_id", "title", "genres"]]

    keep_users = None
    if args.max_user_count:
        unique_users = train_sessions["user_id"].drop_duplicates()
        if len(unique_users) > args.max_user_count:
            sampled = unique_users.sample(args.max_user_count, random_state=42)
            keep_users = set(sampled.tolist())
            train_sessions = train_sessions[train_sessions["user_id"].isin(keep_users)]
        else:
            keep_users = set(unique_users.tolist())
    if keep_users is not None:
        music_df = music_df[music_df["user_id"].isin(keep_users)]
        if amazon_df is not None:
            amazon_df = amazon_df[amazon_df["user_id"].isin(keep_users)]

    user_text = build_user_text(train_sessions, music_df, amazon_df)
    movie_text = build_movie_text(metadata)

    vectorizer = HashingVectorizer(n_features=args.hash_dim, alternate_sign=False)
    user_matrix, user_index = vectorize(user_text, vectorizer)
    movie_matrix, movie_index = vectorize(movie_text, vectorizer)

    interactions = train_sessions[["user_id", "movie_id"]]
    if args.max_train_samples:
        interactions = interactions.sample(min(args.max_train_samples, len(interactions)), random_state=42)

    movie_ids = np.array(list(movie_index.keys()))
    model = TwoTowerModel(args.hash_dim, args.embedding_dim).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    def sample_negative(size: int) -> np.ndarray:
        return np.random.choice(movie_ids, size=size)

    dataset = interactions.values
    for epoch in range(args.epochs):
        np.random.shuffle(dataset)
        losses = []
        for start in range(0, len(dataset), args.batch_size):
            batch = dataset[start : start + args.batch_size]
            mask = [(u in user_index) and (pos in movie_index) for u, pos in batch]
            if not any(mask):
                continue
            batch = batch[mask]
            u_ids = batch[:, 0]
            pos_ids = batch[:, 1]
            neg_ids = sample_negative(len(batch))

            u_vec = torch.from_numpy(user_matrix[[user_index[u] for u in u_ids]])
            pos_vec = torch.from_numpy(movie_matrix[[movie_index[m] for m in pos_ids]])
            neg_ids = [nid for nid in neg_ids if nid in movie_index]
            if len(neg_ids) < len(batch):
                additional = np.random.choice(movie_ids, len(batch) - len(neg_ids))
                neg_ids.extend(additional)
            neg_vec = torch.from_numpy(movie_matrix[[movie_index[m] for m in neg_ids[: len(batch)]]])
            u_vec = u_vec.to(DEVICE)
            pos_vec = pos_vec.to(DEVICE)
            neg_vec = neg_vec.to(DEVICE)

            optimizer.zero_grad()
            user_emb, pos_emb = model(u_vec, pos_vec)
            _, neg_emb = model(u_vec, neg_vec)
            pos_score = (user_emb * pos_emb).sum(dim=1)
            neg_score = (user_emb * neg_emb).sum(dim=1)
            loss = -torch.log(torch.sigmoid(pos_score - neg_score)).mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Epoch {epoch+1}/{args.epochs} loss {np.mean(losses):.4f}")

    with torch.no_grad():
        user_embs = model.user_tower(torch.from_numpy(user_matrix).to(DEVICE)).cpu().numpy()
        movie_embs = model.item_tower(torch.from_numpy(movie_matrix).to(DEVICE)).cpu().numpy()

    scores = user_embs @ movie_embs.T
    recs: Dict[str, list[str]] = {}
    movie_id_list = list(movie_index.keys())
    for uid, idx in user_index.items():
        ranked = np.argsort(-scores[idx])[: args.top_k]
        recs[str(uid)] = [str(movie_id_list[i]) for i in ranked]

    Path(args.output).write_text(json.dumps(recs))
    print(f"Saved two-tower recommendations for {len(recs)} users to {args.output}.")


if __name__ == "__main__":
    main()
