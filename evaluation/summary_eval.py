"""Do the numbers in the summaries match the source data, and does the check catch bad ones?"""

from __future__ import annotations

import copy
import json
import re

import numpy as np

from segmentpulse.pipeline import DB_PATH
from segmentpulse.storage.db import Database
from segmentpulse.summarize.prompt import template
from segmentpulse.summarize.validate import number_report, validate


def _corrupt(out: dict, rng) -> dict | None:
    """Change one number in the summary by 15% to 60%, as an inventing model might."""
    bad = copy.deepcopy(out)
    spots = list(re.finditer(r"(?<![\w.])\d+(?:\.\d+)?", bad["summary"]))
    spots = [m for m in spots if float(m.group()) >= 1]
    if not spots:
        return None
    m = spots[rng.integers(len(spots))]
    raw = m.group()
    value = float(raw) * (1 + rng.choice([-1, 1]) * rng.uniform(0.15, 0.6))
    new = f"{value:.{len(raw.split('.')[1]) if '.' in raw else 0}f}"
    if new == raw:
        return None
    bad["summary"] = bad["summary"][: m.start()] + new + bad["summary"][m.end() :]
    return bad


def evaluate() -> dict:
    if not DB_PATH.exists():
        return {"note": "Run the pipeline first."}
    with Database(DB_PATH, read_only=True) as db:
        if "summaries" not in db.tables():
            return {"note": "Run the pipeline first."}
        df = db.read("summaries")
    rng = np.random.default_rng(0)
    result: dict = {"summaries": len(df)}
    t_checked = t_matched = caught = tried = 0
    for source in map(json.loads, df["input"]):
        out = template(source)
        c, m, _ = number_report(out, source)
        t_checked, t_matched = t_checked + c, t_matched + m
        bad = _corrupt(out, rng)
        if bad is not None:
            tried += 1
            caught += bool(validate(bad, source))
    result["template"] = {"numbers": t_checked, "match_share": t_matched / t_checked}
    result["corrupted"] = {"tried": tried, "caught_share": caught / tried}
    llm = df[df["source"].isin(["llm", "llm_cached"])]
    if len(llm):
        c = m = 0
        for r in llm.to_dict("records"):
            out = {**r, "key_changes": json.loads(r["key_changes"])}
            a, b, _ = number_report(out, json.loads(r["input"]))
            c, m = c + a, m + b
        result["llm"] = {"summaries": len(llm), "numbers": c, "match_share": m / max(c, 1)}
        result["llm"]["rejected_first_try"] = int((llm["problems"] != "").sum())
    else:
        result["llm"] = None
    result["template_after_failure"] = int((df["source"] == "template_after_failure").sum())
    return result
