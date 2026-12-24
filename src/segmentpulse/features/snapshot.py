"""Weekly customer snapshot over a rolling window. Never reads past the cutoff."""

from __future__ import annotations

import numpy as np
import pandas as pd

STATIC = ["city_tier", "age_band", "acquisition_channel", "account_age_days"]
NUMERIC = [
    "recency_days",
    "order_count",
    "total_spend",
    "avg_order_value",
    "discount_pct",
    "cod_share",
    "return_rate",
    "category_count",
]


class Store:
    """Raw tables sorted by date, with evaluation-only columns dropped on entry.

    ``true_archetype`` and ``planted_events`` never get past this class, so the
    pipeline cannot use them by accident.
    """

    def __init__(self, customers: pd.DataFrame, orders: pd.DataFrame, reviews: pd.DataFrame):
        self.customers = customers.drop(columns=["true_archetype"], errors="ignore").reset_index(
            drop=True
        )
        index = pd.Series(np.arange(len(self.customers)), index=self.customers["customer_id"])
        self.orders = orders.sort_values("order_date", kind="stable").reset_index(drop=True)
        self.reviews = reviews.sort_values("review_date", kind="stable").reset_index(drop=True)
        self.order_cust = index.loc[self.orders["customer_id"]].to_numpy()
        self.review_cust = index.loc[self.reviews["customer_id"]].to_numpy()
        self.order_dates = self.orders["order_date"].to_numpy()
        self.review_dates = self.reviews["review_date"].to_numpy()
        self.is_cod = (self.orders["payment_mode"] == "cod").to_numpy()
        self.category = pd.factorize(self.orders["category"], sort=True)[0]
        self.n_customers = len(self.customers)

    def order_slice(self, first, last) -> slice:
        """Rows with first <= order_date <= last."""
        lo = np.searchsorted(self.order_dates, np.datetime64(first), "left")
        return slice(lo, np.searchsorted(self.order_dates, np.datetime64(last), "right"))

    def review_slice(self, first, last) -> slice:
        lo = np.searchsorted(self.review_dates, np.datetime64(first), "left")
        return slice(lo, np.searchsorted(self.review_dates, np.datetime64(last), "right"))


def snapshot(store: Store, cutoff: pd.Timestamp, window_weeks: int) -> pd.DataFrame:
    """Features for customers with at least one order in the window ending at ``cutoff``."""
    first = cutoff - pd.Timedelta(days=7 * window_weeks - 1)
    s = store.order_slice(first, cutoff)
    cust, o = store.order_cust[s], store.orders.iloc[s]
    n = store.n_customers
    count = np.bincount(cust, minlength=n)
    active = np.flatnonzero(count)
    k = count[active]

    def total(values):
        return np.bincount(cust, weights=np.asarray(values, float), minlength=n)[active]

    last = np.full(n, np.datetime64("1900-01-01", "D"))
    np.maximum.at(last, cust, o["order_date"].to_numpy().astype("datetime64[D]"))
    # A return counts only once it has happened, not when the simulator decided it.
    returned = (o["return_date"].notna() & (o["return_date"] <= cutoff)).to_numpy()
    pairs = np.unique(np.stack([cust, store.category[s]]), axis=1)[0]

    df = store.customers.iloc[active].copy()
    df["account_age_days"] = (cutoff - df["signup_date"]).dt.days
    df["recency_days"] = (np.datetime64(cutoff, "D") - last[active]).astype(int)
    df["order_count"] = k
    df["total_spend"] = total(o["amount"])
    df["avg_order_value"] = df["total_spend"] / k
    df["discount_pct"] = total(o["discount_pct"]) / k
    df["cod_share"] = total(store.is_cod[s]) / k
    df["return_rate"] = total(returned) / k
    df["category_count"] = np.bincount(pairs, minlength=n)[active]

    r = store.review_slice(first, cutoff)
    rc = store.review_cust[r]
    rn = np.bincount(rc, minlength=n)[active]
    rs = np.bincount(rc, weights=store.reviews["rating"].to_numpy()[r], minlength=n)[active]
    df["has_review"] = (rn > 0).astype(int)
    df["avg_rating"] = np.where(rn > 0, rs / np.maximum(rn, 1), np.nan)
    df.index = active
    return df.drop(columns=["signup_date"])


def review_means(store: Store, vectors: np.ndarray, cutoff, window_weeks: int, active):
    """Mean review vector per active customer; NaN rows where there is no review."""
    first = cutoff - pd.Timedelta(days=7 * window_weeks - 1)
    r = store.review_slice(first, cutoff)
    rc = store.review_cust[r]
    pos = np.full(store.n_customers, -1)
    pos[active] = np.arange(len(active))
    keep = pos[rc] >= 0
    rows, vec = pos[rc][keep], vectors[r][keep]
    out = np.zeros((len(active), vectors.shape[1]))
    np.add.at(out, rows, vec)
    n = np.bincount(rows, minlength=len(active))
    out[n == 0] = np.nan
    return out / np.maximum(n, 1)[:, None]
