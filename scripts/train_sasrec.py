#!/usr/bin/env python3
"""Train SASRec sequential model on MovieLens sessions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from tune2stream.models.sequential.sasrec import SASRecConfig, SASRecEncoder

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SequenceDataset(Dataset):
    def __init__(self, sequences: List[np.ndarray], targets: List[int]):
        self.sequences = sequences
        self.targets = targets

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.sequences[idx]).long(),
            torch.tensor(self.targets[idx]).long(),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=str, default="data/processed_large/sessions.parquet")
    parser.add_argument("--output", type=str, default="data/processed_large/recs_sasrec.json")
    parser.add_argument("--max-seq-len", type=int, default=50)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--max-train-users", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=100)
    return parser.parse_args()


def prepare_sequences(df: pd.DataFrame, max_seq_len: int, max_users: int | None) -> Tuple[List[np.ndarray], List[int]]:
    sequences = []
    targets = []
    for user_id, group in df.groupby("user_id"):
        items = group.sort_values("timestamp")["movie_idx"].tolist()
        if len(items) < 2:
            continue
        for t in range(1, len(items)):
            start = max(0, t - max_seq_len)
            seq = items[start:t]
            seq = seq[-max_seq_len:]
            padding = [0] * (max_seq_len - len(seq))
            sequences.append(np.array(padding + seq, dtype=np.int64))
            targets.append(items[t])
        if max_users and len(sequences) > max_users * 5:
            break
    return sequences, targets


def main() -> None:
    args = parse_args()
    sessions = pd.read_parquet(args.sessions)
    sessions = sessions.copy()
    sessions["timestamp"] = pd.to_datetime(sessions["timestamp"], errors="coerce")
    sessions = sessions.dropna(subset=["timestamp"])
    sessions["movie_id"] = sessions["movie_id"].astype(int)

    train_df = sessions[sessions.get("split", "train") != "val"]
    item_ids = sorted(train_df["movie_id"].unique())
    item2idx = {item: idx + 1 for idx, item in enumerate(item_ids)}  # 0 reserved for padding
    train_df["movie_idx"] = train_df["movie_id"].map(item2idx)

    sequences, targets = prepare_sequences(train_df, args.max_seq_len, args.max_train_users)
    dataset = SequenceDataset(sequences, targets)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    config = SASRecConfig(
        num_items=len(item_ids),
        hidden_dim=args.embedding_dim,
        max_seq_len=args.max_seq_len,
    )
    encoder = SASRecEncoder(config).to(DEVICE)
    output_layer = torch.nn.Linear(args.embedding_dim, config.num_items + 1).to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(output_layer.parameters()), lr=args.learning_rate)

    for epoch in range(args.num_epochs):
        encoder.train()
        output_layer.train()
        losses = []
        for seq_batch, target_batch in loader:
            seq_batch = seq_batch.to(DEVICE)
            target_batch = target_batch.to(DEVICE)
            optimizer.zero_grad()
            hidden = encoder(seq_batch)
            logits = output_layer(hidden)
            loss = criterion(logits, target_batch)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Epoch {epoch+1}/{args.num_epochs} loss {np.mean(losses):.4f}")

    encoder.eval()
    output_layer.eval()
    user_sequences = train_df.groupby("user_id").apply(
        lambda g: [item2idx.get(mid, 0) for mid in g.sort_values("timestamp")["movie_id"].tolist()]
    )

    recs: Dict[str, List[str]] = {}
    with torch.no_grad():
        for user_id, seq in user_sequences.items():
            seq = seq[-args.max_seq_len :]
            seq = [0] * (args.max_seq_len - len(seq)) + seq
            seq_tensor = torch.tensor(seq, dtype=torch.long, device=DEVICE).unsqueeze(0)
            hidden = encoder(seq_tensor)
            logits = output_layer(hidden)
            scores = logits.squeeze(0).cpu().numpy()
            seen = set(user_sequences[user_id])
            ranked = [
                item_ids[idx - 1]
                for idx in np.argsort(-scores)[0 : args.top_k + len(seen)]
                if idx > 0 and idx <= len(item_ids) and idx not in seen
            ]
            recs[str(user_id)] = [str(mid) for mid in ranked[: args.top_k]]

    Path(args.output).write_text(json.dumps(recs))
    print(f"Saved SASRec recommendations for {len(recs)} users to {args.output}.")


if __name__ == "__main__":
    main()
