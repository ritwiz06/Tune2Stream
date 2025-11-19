"""Fairness metrics for ranking."""
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np


def exposure_disparity(
    rankings: Dict[int, List[int]],
    group_membership: Dict[int, str],
    discount: Iterable[float] | None = None,
) -> float:
    """Compute exposure disparity across groups using discounted exposure."""
    if discount is None:
        discount = [1.0 / np.log2(r + 2) for r in range(100)]
    discount = list(discount)

    exposure: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for recs in rankings.values():
        for rank, item in enumerate(recs):
            decay = discount[rank] if rank < len(discount) else discount[-1]
            group = group_membership.get(item, "unknown")
            exposure[group] = exposure.get(group, 0.0) + decay
            counts[group] = counts.get(group, 0) + 1

    if not exposure:
        return 0.0

    mean_exp = np.mean(list(exposure.values()))
    return float(np.mean([(exp - mean_exp) ** 2 for exp in exposure.values()]))
