"""What do the segments add to the alerts?   python -m evaluation.segments_value

1. Detection: the same detector with every customer in one group, tuned on the same
   development datasets, scored on the same test datasets.
2. Direction: when a problem hits one kind of customer, how well do the segments named in
   the alert point to them? One group cannot point to anyone.
"""

from __future__ import annotations

import copy
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from segmentpulse.config import ROOT, load_config
from segmentpulse.features.snapshot import Store
from segmentpulse.segment.tracker import SegmentTracker
from segmentpulse.simulate.generate import generate

from . import drift_eval
from .common import DEV_SEEDS, TEST_SEEDS, apply, run_many

# Lower limits than for segments, because one large group is less noisy.
GRID = {
    "drift.psi_alert": [0.01, 0.02, 0.03, 0.05, 0.08, 0.10],
    "drift.size_change_alert": [0.1, 0.2, 0.3, 0.5],
    "drift.noise_multiplier": [2.0, 3.0],
    "drift.returning_ratio": [0.8, 1.0],
}


def one_group(result: dict) -> dict:
    out = {**result, "records": []}
    for rec in result["records"]:
        r = copy.copy(rec)
        r.sizes, r.migration = {"EVERYONE": sum(rec.sizes.values())}, {}
        r.observed = {m: {"EVERYONE": v["ALL"], "ALL": v["ALL"]} for m, v in rec.observed.items()}
        out["records"].append(r)
    return out


def _grid(job):
    result, combos = job
    return [drift_eval.score(result, o) for o in combos]


def _membership(seed: int) -> dict:
    """(week, segment) -> number of customers of each true type. Used for scoring only."""
    cfg = apply(load_config(), {})
    data = generate(cfg, seed=seed, events="random")
    truth = data["customers"]["true_archetype"].to_numpy()
    store = Store(data["customers"], data["orders"], data["reviews"])
    tracker, out = SegmentTracker(cfg).fit(store), {}
    for week in range(tracker.first_week, cfg["data"]["weeks"]):
        lab = tracker.step(store, week).labels
        table = pd.crosstab(lab.to_numpy(), truth[lab.index.to_numpy()])
        out[week] = table
    return out


def direction(result: dict, tables: dict) -> list[dict]:
    """For each correct alert on a problem that hits one customer type."""
    _, decisions = drift_eval.detect(result)
    ev = result["events"]
    ev = ev[(ev["kind"] == "unexpected") & (ev["affected_group"] != "all")]
    rows = []
    for a in (d for d in decisions if d["action"] == "alert"):
        for e in ev.itertuples():
            if not e.start_week <= a["week"] <= e.end_week + drift_eval.GRACE_WEEKS:
                continue
            if (a["metric"], a["direction"]) not in drift_eval.EXPECTED[e.change]:
                continue
            t = tables[a["week"] - 1]  # drift is measured on last week's segments
            named = t.loc[[s for s in a["segments"] if s in t.index]]
            hit = e.affected_group
            rows.append(
                {
                    "seed": result["seed"],
                    "week": a["week"],
                    "group": hit,
                    "share_of_customers_named": named.to_numpy().sum() / t.to_numpy().sum(),
                    "share_of_affected_named": named[hit].sum() / t[hit].sum(),
                    "affected_in_named": named[hit].sum() / named.to_numpy().sum(),
                    "affected_overall": t[hit].sum() / t.to_numpy().sum(),
                }
            )
    return rows


def main():
    test, dev = run_many(TEST_SEEDS), run_many(DEV_SEEDS)
    combos = [dict(zip(GRID, v, strict=True)) for v in itertools.product(*GRID.values())]
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, spawn) as ex:
        per_seed = list(ex.map(_grid, [(one_group(r), combos) for r in dev]))
        tables = list(ex.map(_membership, TEST_SEEDS))
    f1 = [drift_eval.pooled([p[i] for p in per_seed])["f1"] for i in range(len(combos))]
    best = combos[int(np.argmax(f1))]
    ours = [drift_eval.score(r) for r in test]
    one = [drift_eval.score(one_group(r), best) for r in test]
    rows = [x for r, t in zip(test, tables, strict=True) for x in direction(r, t)]
    df = pd.DataFrame(rows)
    out = ROOT / "docs" / "evaluation"
    df.round(4).to_csv(out / "segments_direction.csv", index=False)
    cols = ["share_of_customers_named", "share_of_affected_named", "affected_in_named",
            "affected_overall"]  # fmt: skip
    summary = {k: float(v) for k, v in drift_eval.summarise(one).items()}
    result = {
        "tuned": best,
        "one_group": summary,
        "intervals": drift_eval.intervals(one),
        "difference": drift_eval.intervals(ours, one),
        "direction": {
            "alerts": len(df),
            **df[cols].mean().to_dict(),
            "better_than_chance": int((df["affected_in_named"] > df["affected_overall"]).sum()),
            "by_group": df.groupby("group")[cols].mean().round(3).to_dict("index"),
        },
    }
    (out / "segments_value.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
