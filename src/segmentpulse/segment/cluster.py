"""Weekly clustering with a warm start, and the choice of k."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def choose_k(x: np.ndarray, k_range, min_share: float, seed: int = 0) -> tuple[int, list[dict]]:
    """Score each k by silhouette and bootstrap stability; drop ks with tiny segments."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(k_range[0], k_range[1] + 1):
        base = KMeans(k, n_init=5, random_state=seed).fit(x)
        aris = []
        for b in range(4):
            idx = rng.choice(len(x), len(x) // 2, replace=False)
            other = KMeans(k, n_init=2, random_state=b).fit(x[idx])
            aris.append(adjusted_rand_score(base.labels_, other.predict(x)))
        share = np.bincount(base.labels_, minlength=k).min() / len(x)
        sil = silhouette_score(x, base.labels_, sample_size=min(3000, len(x)), random_state=seed)
        rows.append(
            {
                "k": k,
                "silhouette": float(sil),
                "stability": float(np.mean(aris)),
                "min_share": float(share),
                "readable": bool(share >= min_share),
            }
        )
    ok = [r for r in rows if r["readable"]] or rows
    top = max(r["silhouette"] for r in ok)
    for r in rows:
        r["score"] = r["silhouette"] / top + r["stability"]
    best = max(ok, key=lambda r: r["score"])
    return best["k"], rows


def cluster(x: np.ndarray, k: int, previous_centroids=None, seed: int = 0):
    """Return labels and centroids. A warm start begins at last week's centroids."""
    if previous_centroids is not None and previous_centroids.shape == (k, x.shape[1]):
        km = KMeans(k, init=previous_centroids, n_init=1).fit(x)
    else:
        km = KMeans(k, n_init=5, random_state=seed).fit(x)
    return km.labels_, km.cluster_centers_
