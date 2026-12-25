"""Test the alerts on real orders: Online Retail II (UCI), with problems planted in them.

Download the data as described in evaluation/public_data.py, then run:
    python -m evaluation.real_drift

The orders, customers and Christmas peaks are real. The settings are the ones tuned on
simulated data and are not adjusted here. Two questions:

1. How many alerts do the untouched orders raise, with and without the calendar? Nobody
   labelled this history, so this is a count, not a precision.
2. If a known problem is planted in the real orders, is it caught? An alert counts only if
   the untouched orders do not raise the same one in the same weeks.
"""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from segmentpulse.calendar import Window
from segmentpulse.config import ROOT, load_config
from segmentpulse.drift.agent import Incidents
from segmentpulse.drift.detector import DriftDetector
from segmentpulse.segment.cluster import cluster
from segmentpulse.segment.match import match_segments, similarity
from segmentpulse.segment.tracker import METRICS, WeekRecord

from .common import apply
from .public_data import WINDOW, features, load

K = 5  # chosen by evaluation/public_data.py
RUNS = 100
GRACE_WEEKS = 3
# The season a shop would mark in its calendar beforehand: October to New Year.
SEASONS = [("2009-10-01", "2010-01-01"), ("2010-10-01", "2011-01-01"), ("2011-10-01", "2012-01-01")]
EXPECTED = {
    "orders_down": {("orders_per_customer", "down"), ("segment_size", "down")},
    "basket_down": {("order_value", "down")},
}
WEEK = pd.Timedelta(weeks=1)


def week_of(day, first) -> int:
    return (pd.Timestamp(day) - first).days // 7


def calendar(first) -> list[Window]:
    return [
        Window("christmas", week_of(a, first), week_of(f"{a[:4]}-12-25", first), week_of(b, first))
        for a, b in SEASONS
    ]


def plant(orders: pd.DataFrame, first, rng) -> tuple[pd.DataFrame, dict]:
    """Remove orders from, or shrink the baskets of, a third or all of the customers."""
    change = str(rng.choice(["orders_down", "basket_down"]))
    group = str(rng.choice(["regulars", "all"]))
    start = int(rng.integers(WINDOW + 8, 100))
    end = start + int(rng.integers(4, 7)) - 1
    size = round(float(rng.uniform(0.3, 0.6)), 2)
    day = (orders["date"] - first).dt.days // 7
    hit = (day >= start) & (day <= end) & ~orders["cancelled"]
    if group == "regulars":  # the third that ordered most in the half year before
        past = orders[(day < start) & (day >= start - 26) & ~orders["cancelled"]]
        n = past.groupby("customer").size()
        hit &= orders["customer"].isin(n.index[n.rank(pct=True) > 2 / 3])
    out = orders.copy()
    if change == "orders_down":
        out = out[~(hit & (rng.random(len(out)) < size))]
    else:
        out.loc[hit, "value"] *= 1 - size
    return out, {"change": change, "group": group, "start": start, "end": end, "size": size}


def records(orders: pd.DataFrame, first, last_week: int) -> list[WeekRecord]:
    """The same steps as the main tracker, on the fields this dataset has."""
    out, ref, ids, prev, old_centres, nxt, edges = [], None, None, None, None, K + 1, None
    for week in range(WINDOW, last_week + 1):
        cut = first + (week + 1) * WEEK - pd.Timedelta(days=1)
        x = features(orders, cut)
        if ref is None:
            ref = (x.mean(), x.std())
            v = orders.loc[(orders["date"] <= cut) & ~orders["cancelled"], "value"]
            edges = np.quantile(v, [0.2, 0.4, 0.6, 0.8])
        z = ((x - ref[0]) / ref[1]).clip(-5, 5).to_numpy()
        lab, centres = cluster(z, K, old_centres, seed=week)
        members = [x.index[lab == j].to_numpy() for j in range(K)]
        if prev is None:
            new = [f"SEG-{j + 1:03d}" for j in range(K)]
        else:
            old = [prev.index[prev == s].to_numpy() for s in ids]
            new, _, nxt = match_segments(
                ids, similarity(old, members, old_centres, centres), 0.3, nxt
            )
        labels = pd.Series(np.asarray(new, object)[lab], index=x.index)
        observed = {}
        if prev is not None:
            this = orders[(orders["date"] > cut - WEEK) & (orders["date"] <= cut)]
            observed = _observe(this[~this["cancelled"]], prev, edges)
        empty = pd.DataFrame()
        sizes = labels.value_counts().sort_index().to_dict()
        out.append(WeekRecord(week, None, sizes, {}, empty, [], [], empty, observed))
        ids, prev, old_centres = new, labels, centres
    return out


def _observe(buys, prev, edges) -> dict:
    out = {m: {} for m in METRICS}  # metrics this dataset lacks stay empty and are skipped
    per = buys.groupby("customer").size().reindex(prev.index).fillna(0).astype(int)
    seg = buys["customer"].map(prev)
    for s in [*prev.unique(), "ALL"]:
        n = per if s == "ALL" else per[prev == s]
        out["orders_per_customer"][s] = (
            np.bincount(np.minimum(n, 2), minlength=3).astype(float), float(n.sum()),
        )  # fmt: skip
        v = buys["value"][seg.notna() if s == "ALL" else seg == s].to_numpy()
        # Rare bulk orders of 100 times the usual size would swamp the mean.
        out["order_value"][s] = (
            np.bincount(np.digitize(v, edges), minlength=5).astype(float),
            float(np.minimum(v, 20 * edges[2]).sum()),
        )
    return out


def alerts(recs, first, overrides: dict) -> list[dict]:
    cfg = apply(load_config(), overrides)
    det, inc = DriftDetector(cfg, calendar(first)), Incidents(cfg)
    out = []
    for r in recs:
        out += [
            {k: d[k] for k in ("week", "metric", "direction", "action")}
            for d in inc.step(r.week, det.step(r))
            if d["action"] in ("alert", "review")
        ]
    return out


def _one(job):
    orders, first, last_week, seed, detectors = job
    planted, event = orders, None  # seed None: the untouched orders
    if seed is not None:
        planted, event = plant(orders, first, np.random.default_rng(seed))
    recs = records(planted, first, last_week)
    return event, {n: alerts(recs, first, o) for n, o in detectors.items()}


def caught(event, found, untouched, actions) -> bool:
    def hits(alerts_):
        return {
            (a["metric"], a["direction"])
            for a in alerts_
            if a["action"] in actions
            and event["start"] <= a["week"] <= event["end"] + GRACE_WEEKS
            and (a["metric"], a["direction"]) in EXPECTED[event["change"]]
        }

    return bool(hits(found) - hits(untouched))


def main():
    orders = load()
    first = orders["date"].min()
    last_week = week_of(orders["date"].max(), first) - 1  # the last full week
    tuned = json.loads((ROOT / "docs" / "evaluation" / "tuning.json").read_text(encoding="utf-8"))
    detectors = {
        "SegmentPulse": {},
        "No calendar": tuned["no_festival_logic"],
        "Mute in season": tuned["mute"],
    }
    jobs = [(orders, first, last_week, s, detectors) for s in [None, *range(RUNS)]]
    # Fresh processes: clustering threads do not survive a fork.
    with ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as ex:
        (_, untouched), *runs = ex.map(_one, jobs)
    season = {w for c in calendar(first) for w in range(c.first_week, c.last_week + 1)}
    result = {"weeks": last_week - WINDOW, "runs": RUNS, "detectors": {}}
    rows = []
    for n in detectors:
        got = [
            {**e, "alerted": caught(e, f[n], untouched[n], {"alert"}),
             "surfaced": caught(e, f[n], untouched[n], {"alert", "review"})}
            for e, f in runs
        ]  # fmt: skip
        rows += [{"detector": n, **g} for g in got]
        own = [a for a in untouched[n] if a["action"] == "alert"]
        result["detectors"][n] = {
            "untouched_alerts": len(own),
            "untouched_alerts_in_season": sum(a["week"] in season for a in own),
            "untouched_reviews": sum(a["action"] == "review" for a in untouched[n]),
            "caught": sum(g["alerted"] for g in got),
            "surfaced": sum(g["surfaced"] for g in got),
        }
    df = pd.DataFrame(rows)
    for by in ("change", "group"):
        result[f"caught_by_{by}"] = (
            df.groupby(["detector", by])["alerted"].agg(["sum", "size"]).reset_index()
        ).to_dict("records")
    out = ROOT / "docs" / "evaluation"
    df.to_csv(out / "real_drift_runs.csv", index=False)
    (out / "real_drift.json").write_text(json.dumps(result, indent=2, default=int) + "\n")
    print(json.dumps(result, indent=2, default=int))
    for n, a in untouched.items():
        print(n, [(x["week"], x["metric"], x["direction"], x["action"]) for x in a])


if __name__ == "__main__":
    main()
