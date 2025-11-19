"""Cross-domain linking utilities."""

from .cross_domain_linker import generate_link_candidates
from .confidence import score_links
from .kg_rag import enrich_with_kg_evidence

__all__ = ["generate_link_candidates", "score_links", "enrich_with_kg_evidence"]
