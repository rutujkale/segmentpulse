"""Keep permanent segment IDs by matching this week's clusters to last week's."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def similarity(old_members, new_members, old_centroids, new_centroids) -> np.ndarray:
    """Mean of Jaccard overlap (shared customers) and centroid closeness, both 0 to 1.

    Overlap ignores customers who are active in only one of the two weeks.
    """
    old_all = np.concatenate(old_members) if old_members else np.array([], int)
    new_all = np.concatenate(new_members) if new_members else np.array([], int)
    common = np.intersect1d(old_all, new_all)
    old_sets = [np.intersect1d(m, common) for m in old_members]
    new_sets = [np.intersect1d(m, common) for m in new_members]
    jac = np.zeros((len(old_sets), len(new_sets)))
    for i, a in enumerate(old_sets):
        for j, b in enumerate(new_sets):
            inter = len(np.intersect1d(a, b, assume_unique=True))
            union = len(a) + len(b) - inter
            jac[i, j] = inter / union if union else 0.0
    dist = np.linalg.norm(old_centroids[:, None] - new_centroids[None], axis=2)
    spread = np.linalg.norm(old_centroids[:, None] - old_centroids[None], axis=2)
    scale = spread[spread > 0].mean() if (spread > 0).any() else 1.0
    return 0.5 * jac + 0.5 * np.exp(-2 * dist / scale)


def match_segments(old_ids, sim: np.ndarray, min_similarity: float, next_id: int):
    """Hungarian match. Returns IDs for new clusters, retired IDs and the next free number."""
    rows, cols = linear_sum_assignment(-sim)
    ids: list[str | None] = [None] * sim.shape[1]
    for i, j in zip(rows, cols, strict=True):
        if sim[i, j] >= min_similarity:
            ids[j] = old_ids[i]
    for j in range(len(ids)):
        if ids[j] is None:
            ids[j] = f"SEG-{next_id:03d}"
            next_id += 1
    return ids, sorted(set(old_ids) - set(ids)), next_id
