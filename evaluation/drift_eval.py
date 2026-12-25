"""Score alerts against planted events, tune on development seeds, report on test seeds."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from segmentpulse.calendar import active_windows, festival_windows
from segmentpulse.config import load_festivals
from segmentpulse.drift.agent import Incidents
from segmentpulse.drift.detector import DriftDetector

from .common import apply, quiet_weeks

# What each planted change should look like: metric and direction.
EXPECTED = {
    "orders_down": {("orders_per_customer", "down"), ("segment_size", "down")},
    "cod_share_up": {("cod_share", "up")},
    "complaints_up": {("rating", "down"), ("returns", "up")},
    "discount_up": {("discount_pct", "up"), ("order_value", "down")},
    "basket_down": {("order_value", "down")},
}
GRACE_WEEKS = 3  # returns are known two weeks late; the recent window adds one


def detect(result: dict, overrides: dict | None = None):
    """Replay stored weekly records through the detector and the alert rules."""
    cfg = apply(result["cfg"], overrides or {})
    windows = festival_windows(cfg, load_festivals())
    det, inc = DriftDetector(cfg, windows), Incidents(cfg)
    rows, decisions = [], []
    for rec in result["records"]:
        r = det.step(rec)
        rows += r
        decisions += inc.step(rec.week, r)
    return pd.DataFrame(rows), decisions


def score(result: dict, overrides: dict | None = None) -> dict:
    rows, decisions = detect(result, overrides)
    cfg, windows = result["cfg"], festival_windows(result["cfg"], load_festivals())
    first = int(rows["week"].min())
    ev = result["events"]
    ev = ev[(ev["kind"] == "unexpected") & (ev["start_week"] >= first)]
    alerts = [d for d in decisions if d["action"] == "alert"]
    reviews = [d for d in decisions if d["action"] == "review"]
    hits, delays, true_alerts, true_list = set(), {}, 0, []
    review_hits, true_reviews = set(), 0
    for a in reviews:
        found = {
            e.event_id
            for e in ev.itertuples()
            if e.start_week <= a["week"] <= e.end_week + GRACE_WEEKS
            and (a["metric"], a["direction"]) in EXPECTED[e.change]
        }
        review_hits |= found
        true_reviews += bool(found)
    for a in alerts:
        matched = False
        for e in ev.itertuples():
            in_time = e.start_week <= a["week"] <= e.end_week + GRACE_WEEKS
            if in_time and (a["metric"], a["direction"]) in EXPECTED[e.change]:
                matched = True
                hits.add(e.event_id)
                delays.setdefault(e.event_id, a["week"] - e.start_week)
        true_alerts += matched
        if matched:
            true_list.append(a)
    quiet = [w for w in quiet_weeks(result["events"], cfg) if w >= first]

    # Label accuracy on rows flagged as changed, where the truth is unambiguous.
    unexpected_ok = unexpected_n = seasonal_ok = seasonal_n = unverified = 0
    echo = cfg["drift"]["baseline_weeks"] + cfg["drift"]["recent_weeks"]
    for r in rows[rows["changed"] & (rows["label"] != "stable")].itertuples():
        d = "up" if r.relative_change > 0 else "down"
        planted = any(
            e.start_week <= r.week <= e.end_week + GRACE_WEEKS
            and (r.metric, d) in EXPECTED[e.change]
            for e in ev.itertuples()
        )
        # Skip rows that a planted event could also explain, in either direction.
        near = any(
            e.start_week <= r.week <= e.end_week + echo
            and r.metric in {m for m, _ in EXPECTED[e.change]}
            for e in ev.itertuples()
        )
        if r.label == "seasonal_unverified":
            unverified += 1
        elif planted:
            unexpected_n += 1
            unexpected_ok += r.label == "unexpected"
        elif not near and active_windows(windows, r.week, echo):
            seasonal_n += 1
            seasonal_ok += r.label != "unexpected"
    # Events that overlap a festival window with no earlier occurrence cannot be verified.
    blind = 0
    for e in ev.itertuples():
        labels = {
            r.label
            for r in rows[
                (rows["week"] >= e.start_week) & (rows["week"] <= e.end_week)
            ].itertuples()
            if (r.metric, "up" if r.relative_change > 0 else "down") in EXPECTED[e.change]
        }
        blind += e.event_id not in hits and "seasonal_unverified" in labels
    half = cfg["data"]["weeks"] // 2
    late = ev[ev["start_week"] >= half]
    return {
        "seed": result["seed"],
        "year2_events": len(late),
        "year2_caught": int(late["event_id"].isin(hits).sum()),
        "year2_alerts": sum(a["week"] >= half for a in alerts),
        "year2_true_alerts": sum(a["week"] >= half for a in true_list),
        "events": len(ev),
        "caught": len(hits),
        "alerts": len(alerts),
        "true_alerts": true_alerts,
        "false_alerts": len(alerts) - true_alerts,
        "blind_misses": blind,
        "reviews": len(reviews),
        "true_reviews": true_reviews,
        "surfaced": len(hits | review_hits),
        "delays": list(delays.values()),
        "quiet_weeks": len(quiet),
        "quiet_alerts": sum(a["week"] in quiet for a in alerts),
        "weeks": int(rows["week"].max()) - first + 1,
        "unexpected_ok": unexpected_ok,
        "unexpected_n": unexpected_n,
        "seasonal_ok": seasonal_ok,
        "seasonal_n": seasonal_n,
        "unverified": unverified,
        "missed": [
            (e.change, e.affected_group, e.strength, e.start_week)
            for e in ev.itertuples()
            if e.event_id not in hits
        ],
    }


def summarise(scores: list[dict]) -> dict:
    """Average and spread over seeds. Precision with no alerts is undefined and skipped."""
    df = pd.DataFrame(scores)
    prec = df["true_alerts"] / df["alerts"].where(df["alerts"] > 0)
    rec = df["caught"] / df["events"]
    f1 = 2 * prec * rec / (prec + rec)
    pooled_p = df["true_alerts"].sum() / max(df["alerts"].sum(), 1)
    pooled_r = df["caught"].sum() / df["events"].sum()
    delays = [d for x in df["delays"] for d in x]
    seasonal = df["seasonal_ok"].sum() / max(df["seasonal_n"].sum(), 1)
    unexpected = df["unexpected_ok"].sum() / max(df["unexpected_n"].sum(), 1)
    n_lab = df["seasonal_n"].sum() + df["unexpected_n"].sum()
    return {
        "precision_mean": prec.mean(),
        "precision_sd": prec.std(),
        "recall_mean": rec.mean(),
        "recall_sd": rec.std(),
        "f1_mean": f1.fillna(0).mean(),
        "pooled_f1": 2 * pooled_p * pooled_r / max(pooled_p + pooled_r, 1e-9),
        "year2_precision": df["year2_true_alerts"].sum() / max(df["year2_alerts"].sum(), 1),
        "year2_recall": df["year2_caught"].sum() / max(df["year2_events"].sum(), 1),
        "year2_events": int(df["year2_events"].sum()),
        "events": int(df["events"].sum()),
        "caught": int(df["caught"].sum()),
        "alerts": int(df["alerts"].sum()),
        "false_alerts": int(df["false_alerts"].sum()),
        "blind_misses": int(df["blind_misses"].sum()),
        "reviews": int(df["reviews"].sum()),
        "true_reviews": int(df["true_reviews"].sum()),
        "reviews_per_year": 52 * df["reviews"].sum() / df["weeks"].sum(),
        "surfaced": int(df["surfaced"].sum()),
        "surfaced_recall": df["surfaced"].sum() / df["events"].sum(),
        "false_per_year": 52 * df["false_alerts"].sum() / df["weeks"].sum(),
        "delay_mean": float(np.mean(delays)) if delays else np.nan,
        "delay_sd": float(np.std(delays)) if delays else np.nan,
        "quiet_alert_rate": df["quiet_alerts"].sum() / max(df["quiet_weeks"].sum(), 1),
        "quiet_weeks": int(df["quiet_weeks"].sum()),
        "seasonal_correct": seasonal,
        "unexpected_correct": unexpected,
        "label_accuracy": (df["seasonal_ok"].sum() + df["unexpected_ok"].sum()) / max(n_lab, 1),
        "balanced_label_accuracy": (seasonal + unexpected) / 2,
        "always_unexpected_accuracy": df["unexpected_n"].sum() / max(n_lab, 1),
        "labelled_rows": int(n_lab),
        "seasonal_rows": int(df["seasonal_n"].sum()),
        "unexpected_rows": int(df["unexpected_n"].sum()),
        "unverified_rows": int(df["unverified"].sum()),
    }


def pooled(scores: list[dict]) -> dict:
    """The headline numbers with all datasets added together."""
    t = {k: sum(s[k] for s in scores) for k in (
        "true_alerts", "alerts", "caught", "events", "false_alerts", "weeks")}  # fmt: skip
    p, r = t["true_alerts"] / max(t["alerts"], 1), t["caught"] / t["events"]
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / max(p + r, 1e-9),
        "false_per_year": 52 * t["false_alerts"] / t["weeks"],
    }


def intervals(ours: list[dict], other: list[dict] | None = None, draws: int = 5000) -> dict:
    """95% bootstrap intervals over datasets, for ours or for the difference ours - other.

    Whole datasets are resampled, and both detectors always see the same ones.
    """
    rng = np.random.default_rng(0)
    n, rows = len(ours), []
    for _ in range(draws):
        pick = rng.integers(0, n, n)
        a = pooled([ours[i] for i in pick])
        b = pooled([other[i] for i in pick]) if other else dict.fromkeys(a, 0.0)
        rows.append({k: a[k] - b[k] for k in a})
    df = pd.DataFrame(rows)
    a, b = pooled(ours), pooled(other) if other else None
    return {
        k: {
            "value": a[k] - (b[k] if b else 0.0),
            "low": float(df[k].quantile(0.025)),
            "high": float(df[k].quantile(0.975)),
        }
        for k in a
    }


GRID = {
    "drift.psi_alert": [0.05, 0.08, 0.10, 0.15],
    "drift.size_change_alert": [0.3, 0.5],
    "drift.noise_multiplier": [2.0, 3.0],
    "drift.seasonal_tolerance": [1.0, 1.5],
    "drift.returning_ratio": [0.8, 1.0],
    "drift.reversal_weeks": [0, 8, 12],
}


def _score_job(job):
    result, overrides = job
    return score(result, overrides)


def _seed_grid(job):
    result, combos = job
    return [score(result, o) for o in combos]


MODES = {
    # Every detector gets a grid search over its own settings.
    "ours": {"drift.festival_logic": [True]},
    "no_festival_logic": {"drift.festival_logic": [False]},
    "mute": {"drift.festival_logic": ["mute"], "drift.mute_echo_weeks": [0, 1]},
}


def tune(results: list[dict], mode: str = "ours") -> tuple[dict, pd.DataFrame]:
    """Grid search on development seeds by pooled F1; ties go to fewer false alerts."""
    from concurrent.futures import ProcessPoolExecutor

    grid = {**GRID, **MODES[mode]}
    if mode != "ours":
        grid.pop("drift.seasonal_tolerance")
    combos = [dict(zip(grid, v, strict=True)) for v in itertools.product(*grid.values())]
    with ProcessPoolExecutor(4) as ex:
        per_seed = list(ex.map(_seed_grid, [(r, combos) for r in results]))
    table = []
    for i, o in enumerate(combos):
        s = summarise([p[i] for p in per_seed])
        table.append({"combo": i, **o, **{k: s[k] for k in (
            "pooled_f1", "precision_mean", "recall_mean", "false_alerts", "caught", "events",
            "surfaced", "reviews", "delay_mean")}})  # fmt: skip
    df = pd.DataFrame(table).sort_values(["pooled_f1", "false_alerts"], ascending=[False, True])
    return combos[int(df.iloc[0]["combo"])], df.drop(columns="combo")
