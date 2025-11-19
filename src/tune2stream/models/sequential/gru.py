"""GRU-based sequential encoder."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class GRUConfig:
    num_items: int
    embedding_dim: int = 64
    hidden_dim: int = 128
    dropout: float = 0.2


class GRUEncoder(nn.Module):
    def __init__(self, config: GRUConfig):
        super().__init__()
        self.embedding = nn.Embedding(config.num_items + 1, config.embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(sequences))
        outputs, hidden = self.gru(emb)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        return hidden[-1]
