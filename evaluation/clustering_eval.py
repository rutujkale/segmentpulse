"""Segment quality against the true archetypes, and stability in quiet weeks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import quiet_weeks


def per_seed(result: dict) -> dict:
    s = result["scores"]
    quiet = quiet_weeks(result["events"], result["cfg"])
    row = {
        "variant": result["variant"],
        "seed": result["seed"],
        "k": result["k"],
        "ari": s["ari"].mean(),
        "silhouette": s["silhouette"].mean(),
        "keep_quiet": s.loc[s["week"].isin(quiet), "keep"].mean(),
        "keep_all": s["keep"].mean(),
    }
    for c in ("rfm_ari", "rfm_same_k_ari", "rfm_silhouette"):
        if c in s:
            row[c] = s[c].mean()
    return row


def table(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([per_seed(r) for r in results])


def separability(seed: int, weeks=(30, 60, 90)) -> float:
    """ARI of a supervised model trained on the true archetypes.

    It shows how much of the truth these features contain at all, so it is a rough
    ceiling for any clustering of them. The pipeline never sees these labels.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import adjusted_rand_score
    from sklearn.model_selection import cross_val_predict

    from segmentpulse.config import load_config
    from segmentpulse.features.snapshot import Store
    from segmentpulse.segment.tracker import SegmentTracker
    from segmentpulse.simulate.generate import generate

    from .common import apply

    cfg = apply(load_config(), {"clustering.k": 5})
    data = generate(cfg, seed=seed, events="random")
    store = Store(data["customers"], data["orders"], data["reviews"])
    tracker = SegmentTracker(cfg).fit(store)
    truth = data["customers"]["true_archetype"].to_numpy()
    out = []
    for w in weeks:
        df, vec = tracker._snap(store, w)
        x, y = tracker.combiner.transform(df, vec), truth[df.index]
        guess = cross_val_predict(HistGradientBoostingClassifier(max_iter=80), x, y, cv=4)
        out.append(adjusted_rand_score(y, guess))
    return float(np.mean(out))
