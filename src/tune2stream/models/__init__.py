"""Model registry for Tune2Stream."""

from .baselines.popularity import PopularityBaseline
from .baselines.item_knn import ItemKNNSimilarity

__all__ = ["PopularityBaseline", "ItemKNNSimilarity"]
