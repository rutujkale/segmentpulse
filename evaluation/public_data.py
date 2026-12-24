"""Run the clustering and matching steps on real orders: Online Retail II (UCI).

Download the file from https://archive.ics.uci.edu/dataset/502/online+retail+ii, unzip it
into data/external/, then run:  python -m evaluation.public_data

The dataset has repeat purchases but no reviews, payment modes, discounts or true groups.
So this checks only that segments can be formed and followed on real behaviour. It cannot
say whether the segments are correct.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from segmentpulse.config import ROOT
from segmentpulse.segment.cluster import choose_k, cluster
from segmentpulse.segment.match import match_segments, similarity

EXTERNAL = ROOT / "data" / "external"
WINDOW, STEP = 12, 1  # weeks; wholesale buyers order less often than the simulated shoppers


def load() -> pd.DataFrame:
    files = sorted([*EXTERNAL.glob("*.xlsx"), *EXTERNAL.glob("*.csv")])
    if not files:
        sys.exit(f"No file in {EXTERNAL}. See the instructions at the top of this script.")
    f = files[0]
    raw = pd.read_csv(f) if f.suffix == ".csv" else pd.concat(pd.read_excel(f, sheet_name=None))
    raw.columns = [c.strip().lower().replace(" ", "").replace("_", "") for c in raw.columns]
    raw = raw.rename(
        columns={"customerid": "customer", "unitprice": "price", "invoiceno": "invoice"}
    )
    raw = raw.dropna(subset=["customer"])
    raw["date"] = pd.to_datetime(raw["invoicedate"]).dt.normalize()
    raw["invoice"] = raw["invoice"].astype(str)
    raw["value"] = raw["quantity"] * raw["price"]
    raw = raw.drop_duplicates()
    raw["cancelled"] = raw["invoice"].str.startswith("C")
    g = raw.groupby(["customer", "invoice", "cancelled", "date"])
    return g.agg(value=("value", "sum"), items=("stockcode", "nunique")).reset_index()


def features(orders: pd.DataFrame, cutoff) -> pd.DataFrame:
    w = orders[(orders["date"] <= cutoff) & (orders["date"] > cutoff - pd.Timedelta(weeks=WINDOW))]
    buys = w[~w["cancelled"]]
    g = buys.groupby("customer")
    x = pd.DataFrame(
        {
            "recency": (cutoff - g["date"].max()).dt.days,
            "orders": np.log1p(g.size()),
            "spend": np.log1p(g["value"].sum().clip(lower=0)),
            "basket": np.log1p(g["value"].mean().clip(lower=0)),
            "variety": np.log1p(g["items"].mean()),
        }
    )
    cancelled = w[w["cancelled"]].groupby("customer").size()
    x["cancel_rate"] = (cancelled.reindex(x.index).fillna(0) / (g.size() + 2)).clip(0, 1)
    return x


def follow(xs, k, warm: bool, matched: bool) -> float:
    """Average share of customers who keep their segment from one week to the next."""
    ids, prev, cen_prev, nxt, keep = [], None, None, k + 1, []
    for i, x in enumerate(xs):
        lab, cen = cluster(x.to_numpy(), k, cen_prev if warm else None, seed=i)
        members = [x.index[lab == j].to_numpy() for j in range(k)]
        if prev is None or not matched:
            new = [f"SEG-{j + 1:03d}" for j in range(k)]
        else:
            old = [prev.index[prev == s].to_numpy() for s in ids]
            new, _, nxt = match_segments(ids, similarity(old, members, cen_prev, cen), 0.3, nxt)
        cur = pd.Series(np.asarray(new, object)[lab], index=x.index)
        if prev is not None:
            both = pd.concat([prev, cur], axis=1, join="inner")
            keep.append((both.iloc[:, 0] == both.iloc[:, 1]).mean())
        ids, prev, cen_prev = new, cur, cen
    return float(np.mean(keep))


def main():
    orders = load()
    first, last = orders["date"].min(), orders["date"].max()
    cuts = pd.date_range(first + pd.Timedelta(weeks=WINDOW), last, freq=f"{7 * STEP}D")
    snaps = [features(orders, c) for c in cuts]
    ref = pd.concat(snaps[:2])  # frozen scaling, as in the main pipeline
    xs = [((s - ref.mean()) / ref.std()).clip(-5, 5) for s in snaps]
    k, table = choose_k(xs[0].to_numpy(), [4, 10], 0.03)
    out = {
        "orders": int((~orders["cancelled"]).sum()),
        "customers": int(orders["customer"].nunique()),
        "first": str(first.date()), "last": str(last.date()), "weeks": len(xs),
        "active_customers_mean": float(np.mean([len(x) for x in xs])),
        "k": k,
        "silhouette": next(r["silhouette"] for r in table if r["k"] == k),
        "stability": next(r["stability"] for r in table if r["k"] == k),
        "keep_warm_matched": follow(xs, k, True, True),
        "keep_cold_matched": follow(xs, k, False, True),
        "keep_cold_unmatched": follow(xs, k, False, False),
    }  # fmt: skip
    path = ROOT / "docs" / "evaluation" / "public_data.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
