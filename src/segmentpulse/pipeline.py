"""Run one week or a range of weeks and store the results."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .alerts.slack import format_alert, send
from .calendar import festival_windows
from .config import PROCESSED, load_config, load_festivals, week_cutoff, week_start
from .drift.agent import Incidents
from .drift.detector import DriftDetector
from .features.snapshot import Store
from .features.text import themes
from .segment.tracker import SegmentTracker
from .storage.db import WEEKLY_TABLES, Database
from .summarize.client import Summariser, llm_call
from .summarize.prompt import build_input, segment_name, split_festivals

DB_PATH = PROCESSED / "segmentpulse.duckdb"
STATE_PATH = PROCESSED / "state.pkl"
SEVERITY = {
    "stable": 0,
    "returning": 1,
    "seasonal": 2,
    "seasonal_unverified": 3,
    "unexpected": 4,
}
MAP_SAMPLE = 400


class Pipeline:
    """Holds everything that carries over from one week to the next."""

    def __init__(self, cfg: dict, store: Store, summariser: Summariser):
        self.cfg, self.store, self.summariser = cfg, store, summariser
        self.tracker = SegmentTracker(cfg).fit(store)
        self.detector = DriftDetector(cfg, festival_windows(cfg, load_festivals()))
        self.incidents = Incidents(cfg)
        self.week = self.tracker.first_week - 1
        self.map_pca = None
        self.past_names: dict[str, list[str]] = {}

    # --- state -----------------------------------------------------------------
    def save(self, path: Path):
        store, summ, vec = self.store, self.summariser, self.tracker.text_vectors
        self.store = self.summariser = self.tracker.text_vectors = None
        try:
            path.write_bytes(pickle.dumps(self))
        finally:
            self.store, self.summariser, self.tracker.text_vectors = store, summ, vec

    @staticmethod
    def load(path: Path, store: Store, summariser: Summariser) -> Pipeline:
        # Only load a state file that this project wrote: pickle can run code.
        self = pickle.loads(path.read_bytes())
        self.store, self.summariser = store, summariser
        self.tracker.prepare(store)
        return self

    # --- one week --------------------------------------------------------------
    def _themes(self, week, labels):
        r = self.store.review_slice(week_start(self.cfg, week), week_cutoff(self.cfg, week))
        rev = self.store.reviews.iloc[r]
        seg = labels.reindex(self.store.review_cust[r]).to_numpy()
        low = (rev["rating"] <= 3).to_numpy()
        out = {s: themes(rev["text"][low & (seg == s)]) for s in labels.unique()}
        out["ALL"] = themes(rev["text"][low])
        return out

    def _names(self, profile: pd.DataFrame, population: dict) -> list[str]:
        """The most common name over eight weeks, so labels do not flicker."""
        names = []
        for p in profile.to_dict("records"):
            past = self.past_names.setdefault(p["segment_id"], [])
            past.append(segment_name(p, population))
            del past[:-8]
            names.append(max(reversed(past), key=past.count))
        # Two segments with the same traits usually differ in how often they order.
        orders = profile["order_count"].tolist()
        out = list(names)
        for i, name in enumerate(names):
            same = [orders[j] for j in range(len(names)) if names[j] == name]
            if len(same) > 1:
                prefix = "Frequent" if orders[i] == max(same) else "Occasional"
                out[i] = f"{prefix} {name[0].lower()}{name[1:]}"
        return out

    def step(self, week: int, live: bool = False, webhook: str | None = None) -> dict:
        """Process one week. ``live`` weeks may use the model and Slack."""
        if week != self.week + 1:
            raise ValueError(f"Expected week {self.week + 1}, got {week}")
        rec = self.tracker.step(self.store, week)
        drift = self.detector.step(rec)
        decisions = self.incidents.step(week, drift)
        self.week = week

        population = rec.snapshot.mean(numeric_only=True).to_dict()
        profile = rec.profile.reset_index()
        profile["name"] = self._names(profile, population)
        names = dict(zip(profile["segment_id"], profile["name"], strict=True))
        by_seg = {s: [r for r in drift if r["segment_id"] == s] for s in names}
        worst = {
            s: max((r["label"] for r in rows), key=SEVERITY.get, default="stable")
            for s, rows in by_seg.items()
        }
        profile["drift_label"] = profile["segment_id"].map(worst)
        profile["migration_rate"] = profile["segment_id"].map(rec.migration).astype(float)
        profile["is_new"] = profile["segment_id"].isin(rec.born)
        found = self._themes(week, rec.labels)
        profile["themes"] = [json.dumps(found.get(s, {})) for s in profile["segment_id"]]

        summaries = []
        for p in profile.to_dict("records"):
            s = p["segment_id"]
            changes = [r for r in by_seg[s] if r["label"] == worst[s] != "stable"]
            changes.sort(key=lambda r: -(r["psi"] or 0))
            near = next((r for r in changes if r["festival"]), None)
            festivals = (
                split_festivals(near["festival"], near["festival_running"]) if near else ([], [])
            )
            data = build_input(
                s, p["name"], week, p, changes, worst[s], festivals, found.get(s, {})
            )
            out = self.summariser(data, use_model=live)
            summaries.append(
                {
                    "week": week,
                    "segment_id": s,
                    "name": out["name"],
                    "summary": out["summary"],
                    "key_changes": json.dumps(out["key_changes"]),
                    "suggested_action": out["suggested_action"],
                    "source": out["source"],
                    "problems": "; ".join(out["problems"]),
                    "input": json.dumps(data, ensure_ascii=False),
                }
            )

        log = []
        for d in decisions:
            text = status = ""
            if d["action"] == "alert":
                text = format_alert(d, names, found["ALL"])
                status = send(text, webhook) if live else "historical_not_sent"
            m = d["main"]
            log.append(
                {
                    "week": week,
                    "metric": d["metric"],
                    "direction": d["direction"],
                    "segments": ", ".join(d["segments"]),
                    "action": d["action"],
                    "reason": d["reason"],
                    "before": m["before"],
                    "after": m["after"],
                    "psi": m["psi"],
                    "message": text,
                    "slack_status": status,
                }
            )

        ids = self.store.customers["customer_id"].to_numpy()
        flows = rec.flows.assign(week=week)
        return {
            "segments": profile.assign(week=week),
            "assignments": pd.DataFrame(
                {
                    "week": week,
                    "customer_id": ids[rec.labels.index],
                    "segment_id": rec.labels.astype(str).to_numpy(),
                }
            ),
            "migration": flows,
            "drift_log": pd.DataFrame(drift),
            "decisions": pd.DataFrame(log),
            "summaries": pd.DataFrame(summaries),
            "segment_map": self._map(rec, week),
        }

    def _map(self, rec, week):
        """A 2-D view of a sample of customers, on axes that stay fixed over time."""
        if self.map_pca is None:
            self.map_pca = PCA(2, random_state=0).fit(rec.vectors)
        rng = np.random.default_rng(week)
        n = len(rec.labels)
        idx = rng.choice(n, min(MAP_SAMPLE, n), replace=False)
        xy = self.map_pca.transform(rec.vectors[idx])
        seg = rec.labels.iloc[idx].astype(str).to_numpy()
        return pd.DataFrame({"week": week, "x": xy[:, 0], "y": xy[:, 1], "segment_id": seg})


def _typed(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Stable column types, so a week of nulls does not change a table's schema."""
    text = {
        "drift_log": ["segment_id", "metric", "label", "festival", "festival_running"],
        "decisions": ["message", "slack_status"],
    }
    number = {
        "drift_log": ["psi", "last_year_change", "migration_rate", "threshold", "before", "after"],
        "decisions": ["psi", "before", "after"],
    }
    for c in text.get(name, []):
        if c in df:
            df[c] = df[c].astype("string")
    for c in number.get(name, []):
        if c in df:
            df[c] = df[c].astype(float)
    return df


def run(first: int | None = None, last: int | None = None, db_path=DB_PATH, state_path=STATE_PATH,
        ask=None, webhook: str | None = None, verbose: bool = True) -> dict:  # fmt: skip
    """Run weeks first..last. With no arguments, run everything from the start.

    ``first`` must follow the last stored week, because each week builds on the one before.
    Only the final week of a run is live: older alerts are stored but not posted.
    """
    cfg = load_config()
    webhook = webhook or os.environ.get("SLACK_WEBHOOK_URL")
    with Database(db_path) as db:
        if "orders" not in db.tables():
            raise SystemExit("No data found. Run the data step first (make data).")
        store = Store(db.read("customers"), db.read("orders"), db.read("reviews"))
        ask = ask or llm_call(cfg["summaries"]["model"], cfg["summaries"]["base_url"])
        summ = Summariser(cfg["summaries"]["model"], db_path.parent / "summary_cache", ask)
        resume = first is not None and state_path.exists()
        if resume:
            pipe = Pipeline.load(state_path, store, summ)
            if first != pipe.week + 1:
                raise SystemExit(
                    f"Weeks run in order. Stored results end at week {pipe.week}, so the next "
                    f"week is {pipe.week + 1}. Run without --from to rebuild from the start."
                )
        else:
            pipe = Pipeline(cfg, store, summ)
            if first is not None and first != pipe.week + 1:
                raise SystemExit(f"Nothing stored yet. The first week is {pipe.week + 1}.")
        start = pipe.week + 1
        last = cfg["data"]["weeks"] - 1 if last is None else last
        if not start <= last < cfg["data"]["weeks"]:
            raise SystemExit(f"Choose a last week from {start} to {cfg['data']['weeks'] - 1}.")
        parts: dict[str, list] = {t: [] for t in WEEKLY_TABLES}
        for week in range(start, last + 1):
            for name, df in pipe.step(week, live=week == last, webhook=webhook).items():
                if len(df):
                    parts[name].append(_typed(name, df))
            if verbose and (week % 10 == 0 or week == last):
                print(f"week {week}: {len(pipe.tracker.labels)} active customers")
        if not resume:
            db.drop_weekly()
            db.replace("k_choice", pd.DataFrame(pipe.tracker.k_table or [{"k": pipe.tracker.k}]))
        for name, frames in parts.items():
            if frames:
                db.write_weeks(name, pd.concat(frames, ignore_index=True), start, last)
        pipe.save(state_path)
    alerts = [d for f in parts["decisions"] for d in f.to_dict("records") if d["action"] == "alert"]
    return {"first": start, "last": last, "alerts": alerts, "k": pipe.tracker.k}
