"""Text feature builders."""
from __future__ import annotations

from typing import Iterable, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_features(
    documents: Iterable[str],
    *,
    max_features: int = 5000,
    ngram_range: Tuple[int, int] = (1, 2),
) -> Tuple[TfidfVectorizer, any]:
    """Fit a TF-IDF model and return the vectorizer with transformed matrix."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    matrix = vectorizer.fit_transform(documents)
    return vectorizer, matrix
