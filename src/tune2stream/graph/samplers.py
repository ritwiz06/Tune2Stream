"""Sampling utilities for graph mini-batch training."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List


@dataclass
class NeighborSamplerConfig:
    sizes: List[int]
    replace: bool = False


def uniform_neighbor_sampler(
    node_ids: Iterable[int],
    adjacency: Dict[int, List[int]],
    config: NeighborSamplerConfig,
) -> Dict[int, List[int]]:
    """Sample fixed-size neighborhoods for the provided nodes."""
    sampled: Dict[int, List[int]] = {}
    for node_id in node_ids:
        neighbors = adjacency.get(node_id, [])
        frontier = []
        current = [node_id]
        for size in config.sizes:
            next_hop: List[int] = []
            for src in current:
                neigh = adjacency.get(src, [])
                if not neigh:
                    continue
                if config.replace or len(neigh) <= size:
                    chosen = random.choices(neigh, k=min(size, len(neigh))) if config.replace else neigh
                else:
                    chosen = random.sample(neigh, size)
                frontier.extend(chosen)
                next_hop.extend(chosen)
            current = next_hop
        sampled[node_id] = frontier
    return sampled
