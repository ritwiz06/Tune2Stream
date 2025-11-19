"""Minimal SASRec-style encoder."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class SASRecConfig:
    num_items: int
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.2
    max_seq_len: int = 50


class SASRecEncoder(nn.Module):
    def __init__(self, config: SASRecConfig):
        super().__init__()
        self.item_embedding = nn.Embedding(config.num_items + 1, config.hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(sequences.size(1), device=sequences.device).unsqueeze(0)
        x = self.item_embedding(sequences) + self.position_embedding(positions)
        x = self.dropout(x)
        mask = sequences.eq(0)
        encoded = self.encoder(x, src_key_padding_mask=mask)
        # Return last non-padding representation
        lengths = (~mask).sum(dim=1) - 1
        lengths = torch.clamp(lengths, min=0)
        return encoded[torch.arange(encoded.size(0)), lengths]
