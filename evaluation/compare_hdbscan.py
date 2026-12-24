"""One-off comparison of k-means with HDBSCAN on development seeds (never test seeds)."""

from __future__ import annotations

import json

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from segmentpulse.config import ROOT, load_config
from segmentpulse.features.snapshot import Store
from segmentpulse.segment.tracker import SegmentTracker
from segmentpulse.simulate.generate import generate

from .common import DEV_SEEDS, apply


def main():
    rows = []
    for seed in DEV_SEEDS[:3]:
        cfg = apply(load_config(), {"clustering.k": 5})
        data = generate(cfg, seed=seed, events="random")
        store = Store(data["customers"], data["orders"], data["reviews"])
        tracker = SegmentTracker(cfg).fit(store)
        truth = data["customers"]["true_archetype"].to_numpy()
        df, vec = tracker._snap(store, 60)
        x, y = tracker.combiner.transform(df, vec), truth[df.index]
        km = KMeans(5, n_init=5, random_state=0).fit_predict(x)
        rows.append({"seed": seed, "method": "kmeans", "clusters": 5, "noise_share": 0.0,
                     "ari": adjusted_rand_score(y, km)})  # fmt: skip
        z = PCA(8, random_state=0).fit_transform(x)  # density needs few dimensions
        for size in (50, 100, 200):
            lab = HDBSCAN(min_cluster_size=size, min_samples=10, copy=True).fit_predict(z)
            rows.append({"seed": seed, "method": f"hdbscan_{size}", "clusters": int(lab.max() + 1),
                         "noise_share": float(np.mean(lab == -1)),
                         "ari": adjusted_rand_score(y, lab)})  # fmt: skip
    out = ROOT / "docs" / "evaluation" / "hdbscan_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
