"""Knowledge-graph retrieval-augmented generation pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from .kg_store import KnowledgeGraphStore, Triple


@dataclass
class RetrievalResult:
    source: str
    evidence: List[Triple]
    summary: str


@dataclass
class KGRAGPipeline:
    kg: KnowledgeGraphStore
    hops: int = 2

    def retrieve(self, nodes: Iterable[str]) -> List[RetrievalResult]:
        results: List[RetrievalResult] = []
        for node in nodes:
            triples = self.kg.hop(node, depth=self.hops)
            summary = self._summarize(node, triples)
            results.append(RetrievalResult(source=node, evidence=triples, summary=summary))
        return results

    def _summarize(self, node: str, triples: List[Triple]) -> str:
        if not triples:
            return f"No knowledge-graph context available for {node}."
        relations = {rel for _, rel, _ in triples}
        targets = {tail for _, _, tail in triples}
        return (
            f"Node {node} connects via {', '.join(sorted(relations))} to "
            f"{', '.join(sorted(targets))}."
        )
