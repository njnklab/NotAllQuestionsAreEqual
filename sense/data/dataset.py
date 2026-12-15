"""Select acoustic frames from time intervals without using lexical content."""

from typing import List, Tuple

import numpy as np


def _filter_tokens_by_intervals(
    features: np.ndarray,
    timestamps: np.ndarray,
    intervals: List[Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    if not intervals or len(timestamps) == 0:
        return features, timestamps
    keep = np.zeros(len(timestamps), dtype=bool)
    for i, (ts, te) in enumerate(timestamps):
        for s, e in intervals:
            if min(te, e) - max(ts, s) >= 0.05:
                keep[i] = True
                break
    if keep.sum() < 2:
        return features, timestamps
    return features[keep], timestamps[keep]
