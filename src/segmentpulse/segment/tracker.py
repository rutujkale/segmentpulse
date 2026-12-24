"""One week at a time: snapshot -> vector -> clusters -> permanent IDs -> weekly behaviour.

Behaviour for drift is measured on the week's own orders and reviews, grouped by the
segment each customer had at the END OF THE PREVIOUS WEEK. If the current segment were
used, k-means would hide drift: customers whose COD share jumps move to a high-COD
cluster and every cluster keeps looking the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import week_cutoff, week_start
from ..features.combine import Combiner
from ..features.snapshot import Store, review_means, snapshot
from ..features.text import TextEncoder
from .cluster import choose_k, cluster
from .match import match_segments, similarity

DISCOUNT_EDGES = [2.5, 12.5, 22.5, 32.5]
METRICS = ["orders_per_customer", "order_value", "cod_share", "discount_pct", "rating", "returns"]
PROFILE = [
    "order_count", "total_spend", "avg_order_value", "discount_pct", "cod_share", "return_rate",
    "category_count", "recency_days", "account_age_days", "avg_rating",
]  # fmt: skip
RETURN_LAG_DAYS = 14


@dataclass
class WeekRecord:
    week: int
    labels: pd.Series  # customer row -> segment_id
    sizes: dict[str, int]
    migration: dict[str, float]  # share of last week's members now in another segment
    flows: pd.DataFrame  # from, to, customers
    retired: list[str]
    born: list[str]
    profile: pd.DataFrame
    observed: dict  # metric -> segment -> (bin counts, value sum, n)
    snapshot: pd.DataFrame = field(repr=False, default=None)
    vectors: np.ndarray = field(repr=False, default=None)


class SegmentTracker:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        f = cfg["features"]
        self.combiner = Combiner(f["weights"], f["text_pca_dims"], f["rate_prior_orders"])
        use_text = f["weights"].get("text", 0) > 0
        self.encoder = TextEncoder(f["text_backend"] if use_text else "none", f["text_model"])
        self.centroids, self.ids, self.labels = None, [], None
        self.next_id, self.k, self.k_table = 1, cfg["clustering"]["k"], []
        self.text_vectors = None

    @property
    def first_week(self) -> int:
        return max(self.cfg["reference_weeks"])

    def _snap(self, store, week):
        w = self.cfg["snapshot"]["window_weeks"]
        cut = week_cutoff(self.cfg, week)
        df = snapshot(store, cut, w)
        vec = None
        if self.text_vectors is not None:
            vec = review_means(store, self.text_vectors, cut, w, df.index.to_numpy())
        return df, vec

    def prepare(self, store: Store):
        """Encode each review on its own. Nothing here depends on later reviews."""
        self.text_vectors = self.encoder.encode(store.reviews["text"])

    def fit(self, store: Store):
        """Fit scalers, PCA and k on the reference weeks. Called once."""
        cut = week_cutoff(self.cfg, self.first_week)
        known = store.review_slice("1900-01-01", cut)
        self.encoder.fit(store.reviews["text"].iloc[known])
        self.prepare(store)
        snaps = [self._snap(store, w) for w in self.cfg["reference_weeks"]]
        vecs = [v for _, v in snaps] if self.text_vectors is not None else None
        self.combiner.fit([d for d, _ in snaps], vecs)
        x = self.combiner.transform(*snaps[-1])
        c = self.cfg["clustering"]
        if self.k is None:
            self.k, self.k_table = choose_k(x, c["k_range"], c["min_share"], self.cfg["seed"])
        # Fixed bins for basket value, from orders known by the end of the reference period.
        s = store.order_slice("1900-01-01", cut)
        amounts = store.orders["amount"].to_numpy()[s]
        self.value_edges = np.quantile(amounts, [0.2, 0.4, 0.6, 0.8])
        return self

    def step(self, store: Store, week: int) -> WeekRecord:
        df, vec = self._snap(store, week)
        x = self.combiner.transform(df, vec)
        warm = self.centroids if self.cfg["clustering"]["warm_start"] else None
        lab, cen = cluster(x, self.k, warm, seed=self.cfg["seed"] + week)
        rows = df.index.to_numpy()
        members = [rows[lab == j] for j in range(self.k)]
        retired, born = [], []
        if self.labels is None:
            ids = [f"SEG-{j + 1:03d}" for j in range(self.k)]
            self.next_id = self.k + 1
        elif self.cfg["matching"]["enabled"]:
            old = [self.labels.index[self.labels == s].to_numpy() for s in self.ids]
            sim = similarity(old, members, self.centroids, cen)
            ids, retired, self.next_id = match_segments(
                self.ids, sim, self.cfg["matching"]["min_similarity"], self.next_id
            )
            born = sorted(set(ids) - set(self.ids))
        else:  # ablation: trust the arbitrary cluster number
            ids = [f"SEG-{j + 1:03d}" for j in range(self.k)]
        labels = pd.Series(np.asarray(ids, dtype=object)[lab], index=rows)

        observed = self._observe(store, week, self.labels) if self.labels is not None else {}
        migration, flows = self._migration(self.labels, labels)
        rec = WeekRecord(
            week=week,
            labels=labels,
            sizes=labels.value_counts().sort_index().to_dict(),
            migration=migration,
            flows=flows,
            retired=retired,
            born=born,
            profile=self._profile(df, labels),
            observed=observed,
            snapshot=df,
            vectors=x,
        )
        self.centroids, self.ids, self.labels = cen, ids, labels
        return rec

    @staticmethod
    def _migration(old, new):
        if old is None:
            return {}, pd.DataFrame(columns=["from_segment", "to_segment", "customers"])
        both = pd.DataFrame({"from_segment": old, "to_segment": new}).dropna()
        moved = both["from_segment"] != both["to_segment"]
        rate = moved.groupby(both["from_segment"]).mean().to_dict()
        flows = both.value_counts().rename("customers").reset_index()
        return rate, flows

    @staticmethod
    def _profile(df, labels):
        g = df[PROFILE].groupby(labels.to_numpy())
        p = g.mean()
        p["customers"] = g.size()
        p["review_share"] = df["has_review"].groupby(labels.to_numpy()).mean()
        for tier in (1, 2, 3):
            p[f"tier{tier}_share"] = (df["city_tier"] == tier).groupby(labels.to_numpy()).mean()
        return p.rename_axis("segment_id")

    def _observe(self, store, week, prev: pd.Series) -> dict:
        """Bin counts for this week's activity by last week's segments."""
        lo, hi = week_start(self.cfg, week), week_cutoff(self.cfg, week)
        names = sorted(prev.unique())
        code = np.full(store.n_customers, -1)
        code[prev.index.to_numpy()] = pd.Categorical(prev, categories=names).codes
        out = {}

        def add(metric, cust, bins, values, n_bins):
            seg = code[cust]
            keep = seg >= 0
            seg, b, v = seg[keep], np.asarray(bins)[keep], np.asarray(values, float)[keep]
            counts = np.zeros((len(names), n_bins))
            np.add.at(counts, (seg, b), 1)
            sums = np.bincount(seg, weights=v, minlength=len(names))
            res = {s: (counts[i], float(sums[i])) for i, s in enumerate(names)}
            res["ALL"] = (counts.sum(axis=0), float(sums.sum()))
            out[metric] = res

        s = store.order_slice(lo, hi)
        cust = store.order_cust[s]
        amount = store.orders["amount"].to_numpy()[s]
        disc = store.orders["discount_pct"].to_numpy()[s]
        per = np.bincount(cust, minlength=store.n_customers)
        everyone = prev.index.to_numpy()
        n = per[everyone]
        add("orders_per_customer", everyone, np.minimum(n, 2), n, 3)
        add("order_value", cust, np.digitize(amount, self.value_edges), amount, 5)
        cod = store.is_cod[s].astype(int)
        add("cod_share", cust, cod, cod, 2)
        add("discount_pct", cust, np.digitize(disc, DISCOUNT_EDGES), disc, 5)
        r = store.review_slice(lo, hi)
        rating = store.reviews["rating"].to_numpy()[r]
        add("rating", store.review_cust[r], rating - 1, rating, 5)
        # Returns mature: look at orders placed two weeks earlier, using returns seen so far.
        lag = pd.Timedelta(days=RETURN_LAG_DAYS)
        q = store.order_slice(lo - lag, hi - lag)
        rd = store.orders["return_date"].iloc[q]
        ret = (rd.notna() & (rd <= hi)).to_numpy().astype(int)
        add("returns", store.order_cust[q], ret, ret, 2)
        return out
