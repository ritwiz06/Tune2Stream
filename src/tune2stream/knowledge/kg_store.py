"""In-memory knowledge-graph store."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import DefaultDict, Dict, Iterable, List, Tuple

Triple = Tuple[str, str, str]


@dataclass
class KnowledgeGraphStore:
    """Lightweight triple store to back KG-RAG retrieval."""

    adjacency: DefaultDict[str, List[Tuple[str, str]]] = None

    def __post_init__(self) -> None:
        if self.adjacency is None:
            self.adjacency = defaultdict(list)

    def add_triples(self, triples: Iterable[Triple]) -> None:
        for head, relation, tail in triples:
            self.adjacency[head].append((relation, tail))

    def neighbors(self, node: str) -> List[Tuple[str, str]]:
        return list(self.adjacency.get(node, []))

    def hop(self, source: str, depth: int = 1) -> List[Triple]:
        frontier = [source]
        visited = set()
        results: List[Triple] = []
        for _ in range(depth):
            next_frontier: List[str] = []
            for node in frontier:
                if node in visited:
                    continue
                visited.add(node)
                for relation, target in self.adjacency.get(node, []):
                    results.append((node, relation, target))
                    next_frontier.append(target)
            frontier = next_frontier
        return results
