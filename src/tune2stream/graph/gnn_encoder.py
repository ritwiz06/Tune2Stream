"""Lightweight placeholder GNN encoder for cross-domain graph embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import torch
import torch.nn as nn


@dataclass
class GraphEncoderConfig:
    num_nodes: int
    embedding_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1


class GraphEmbeddingModel(nn.Module):
    """Simplified neighborhood-averaging encoder (GraphSAGE-style)."""

    def __init__(self, adjacency: Dict[int, List[int]], config: GraphEncoderConfig):
        super().__init__()
        self.adjacency = adjacency
        self.config = config
        self.embedding = nn.Embedding(config.num_nodes, config.embedding_dim)
        self.projections = nn.ModuleList()
        in_dim = config.embedding_dim
        for _ in range(config.num_layers):
            layer = nn.Sequential(
                nn.Linear(in_dim * 2, config.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            )
            self.projections.append(layer)
            in_dim = config.hidden_dim
        self.output_proj = nn.Linear(in_dim, config.embedding_dim)

    def forward(self, node_ids: torch.LongTensor) -> torch.Tensor:
        embeds = self.embedding(node_ids)
        features = embeds
        for layer in self.projections:
            neighbor_feats = self._mean_neighbor_embeddings(node_ids)
            features = layer(torch.cat([features, neighbor_feats], dim=-1))
        return nn.functional.normalize(self.output_proj(features), p=2, dim=-1)

    def _mean_neighbor_embeddings(self, node_ids: torch.LongTensor) -> torch.Tensor:
        neighbor_vectors = []
        for node_id in node_ids.tolist():
            neighbors = self.adjacency.get(node_id, [])
            if not neighbors:
                neighbor_vectors.append(self.embedding.weight.new_zeros(self.config.embedding_dim))
                continue
            neighbor_tensor = torch.tensor(neighbors, device=self.embedding.weight.device, dtype=torch.long)
            neighbor_vectors.append(self.embedding(neighbor_tensor).mean(dim=0))
        return torch.stack(neighbor_vectors)

    def encode_all(self, device: torch.device | None = None) -> torch.Tensor:
        ids = torch.arange(self.config.num_nodes, device=device or self.embedding.weight.device)
        return self.forward(ids)
