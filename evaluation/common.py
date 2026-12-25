"""Shared evaluation runs. This is the only place that joins results with the truth.

Development seeds tune settings. Test seeds are used once, for the reported numbers.
The detector was changed after each earlier round, so those seeds (201 to 210, 301 to 310 and
401 to 430) no longer count as unseen. Alerts are now scored on 501 to 530. The segmentation
code did not change, so segments and ablations stay on 301 to 310.
Every seed has its own customers, orders and planted events.
"""

from __future__ import annotations

import copy
import hashlib
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402

from segmentpulse.calendar import active_windows, festival_windows  # noqa: E402
from segmentpulse.config import PROCESSED, ROOT, load_config, load_festivals  # noqa: E402
from segmentpulse.features.snapshot import Store  # noqa: E402
from segmentpulse.segment.cluster import choose_k  # noqa: E402
from segmentpulse.segment.tracker import SegmentTracker  # noqa: E402
from segmentpulse.simulate.generate import generate  # noqa: E402

from .baseline import rfm_matrix  # noqa: E402

DEV_SEEDS = list(range(101, 113))
TEST_SEEDS = list(range(501, 531))
ABLATION_SEEDS = list(range(301, 311))
CACHE = PROCESSED / "eval"
VARIANTS = {
    "full": {},
    "no_text": {"features.weights.text": 0.0},
    "rating_only": {"features.text_backend": "none"},
    "multilingual": {"features.text_backend": "sentence-transformers"},
    "no_static": {"features.weights.static": 0.0},
    "cold_matched": {"clustering.warm_start": False},
    "cold_unmatched": {"clustering.warm_start": False, "matching.enabled": False},
}


def apply(cfg: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    for path, value in overrides.items():
        node = cfg
        *parents, leaf = path.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return cfg


def run(seed: int, variant: str = "full", overrides: dict | None = None, every: int = 4) -> dict:
    """Run the whole pipeline for one seed and score the segments against the truth."""
    cfg = apply(load_config(), {**VARIANTS.get(variant, {}), **(overrides or {})})
    data = generate(cfg, seed=seed, events="random")
    truth = data["customers"]["true_archetype"].to_numpy()
    store = Store(data["customers"], data["orders"], data["reviews"])
    tracker = SegmentTracker(cfg).fit(store)
    records, scores, prev = [], [], None
    rfm = None
    for week in range(tracker.first_week, cfg["data"]["weeks"]):
        rec = tracker.step(store, week)
        rows = rec.labels.index.to_numpy()
        s = {"week": week, "keep": np.nan}
        if prev is not None:
            both = pd.concat([prev, rec.labels], axis=1, join="inner")
            s["keep"] = float((both.iloc[:, 0] == both.iloc[:, 1]).mean())
        if (week - tracker.first_week) % every == 0:
            s["ari"] = adjusted_rand_score(truth[rows], rec.labels)
            s["silhouette"] = silhouette_score(
                rec.vectors, rec.labels, sample_size=2000, random_state=0
            )
            if variant == "full":
                x = rfm_matrix(rec.snapshot)
                if rfm is None:
                    mean, sd = x.mean(axis=0), x.std(axis=0)
                    c = cfg["clustering"]
                    k, _ = choose_k((x - mean) / sd, c["k_range"], c["min_share"], cfg["seed"])
                    rfm = (mean, sd, k)
                z = (x - rfm[0]) / rfm[1]
                for name, kk in (("rfm", rfm[2]), ("rfm_same_k", tracker.k)):
                    lab = KMeans(kk, n_init=3, random_state=0).fit_predict(z)
                    s[f"{name}_ari"] = adjusted_rand_score(truth[rows], lab)
                    if name == "rfm":
                        s["rfm_silhouette"] = silhouette_score(
                            z, lab, sample_size=2000, random_state=0
                        )
        scores.append(s)
        prev = rec.labels
        rec.snapshot = rec.vectors = rec.labels = None
        records.append(rec)
    return {
        "seed": seed,
        "variant": variant,
        "k": tracker.k,
        "rfm_k": rfm[2] if rfm else None,
        "records": records,
        "scores": pd.DataFrame(scores),
        "events": data["planted_events"],
        "cfg": cfg,
    }


def _fingerprint(variant: str) -> str:
    """Changes whenever the settings or code behind a stored run change.

    Drift settings are left out: they are applied when a stored run is replayed.
    """
    cfg = {k: v for k, v in load_config().items() if k not in ("drift", "summaries")}
    h = hashlib.sha256(repr((sorted(cfg.items(), key=str), VARIANTS[variant])).encode())
    for name in ("events.yaml", "festivals.yaml"):
        h.update((ROOT / "configs" / name).read_bytes())
    for part in ("simulate", "features", "segment"):
        for f in sorted((ROOT / "src" / "segmentpulse" / part).glob("*.py")):
            h.update(f.read_bytes())
    return h.hexdigest()[:10]


def _cached(job):
    seed, variant = job
    path = CACHE / f"{variant}_{seed}_{_fingerprint(variant)}.pkl"
    if path.exists():
        result = pickle.loads(path.read_bytes())
    else:
        result = run(seed, variant)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(result))
    result["cfg"]["drift"] = load_config()["drift"]
    return result


def run_many(seeds, variants=("full",), workers: int | None = None) -> list[dict]:
    jobs = [(s, v) for v in variants for s in seeds]
    with ProcessPoolExecutor(workers or min(4, os.cpu_count() or 1)) as ex:
        return list(ex.map(_cached, jobs))


def quiet_weeks(events: pd.DataFrame, cfg: dict) -> set[int]:
    """Weeks with no planted event of either kind and no after-effects of one."""
    windows = festival_windows(cfg, load_festivals())
    pad = cfg["drift"]["baseline_weeks"] + cfg["drift"]["recent_weeks"]
    out = set()
    for w in range(cfg["data"]["weeks"]):
        if active_windows(windows, w):
            continue
        u = events[events["kind"] == "unexpected"]
        if ((u["start_week"] <= w) & (w <= u["end_week"] + pad)).any():
            continue
        out.add(w)
    return out
