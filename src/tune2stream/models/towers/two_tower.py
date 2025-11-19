"""Two-tower retrieval architecture."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn


@dataclass
class TowerConfig:
    input_dim: int
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1


class MLPEncoder(nn.Module):
    """Simple MLP tower."""

    def __init__(self, config: TowerConfig):
        super().__init__()
        layers = []
        dim = config.input_dim
        for _ in range(config.num_layers - 1):
            layers.extend([nn.Linear(dim, config.hidden_dim), nn.ReLU(), nn.Dropout(config.dropout)])
            dim = config.hidden_dim
        layers.append(nn.Linear(dim, config.hidden_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.net(x), p=2, dim=-1)


class TwoTowerModel(nn.Module):
    """Encodes sessions and movies into a shared embedding space."""

    def __init__(self, session_config: TowerConfig, movie_config: TowerConfig):
        super().__init__()
        self.session_encoder = MLPEncoder(session_config)
        self.movie_encoder = MLPEncoder(movie_config)

    def forward(self, session_features: torch.Tensor, movie_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        session_repr = self.session_encoder(session_features)
        movie_repr = self.movie_encoder(movie_features)
        return session_repr, movie_repr

    def info_nce_loss(self, session_repr: torch.Tensor, movie_repr: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
        logits = session_repr @ movie_repr.T / temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return nn.functional.cross_entropy(logits, labels)
