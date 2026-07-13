from __future__ import annotations

import numpy as np


def causal_alignment_indices(answer_mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (gold-token position, aligned router position) pairs."""
    mask = np.asarray(answer_mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("answer_mask must be one-dimensional")
    return [(i, i - 1) for i in np.flatnonzero(mask) if i > 0]

