"""Planted events: seasonal (from the festival calendar) and unexpected."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..calendar import festival_windows

COLUMNS = ["event_id", "start_week", "end_week", "affected_group", "change", "strength", "kind"]


def unexpected_events(spec: dict, mode: str, weeks: int, rng: np.random.Generator) -> list[dict]:
    if mode == "demo":
        return [dict(e) for e in spec["demo"] if e["end_week"] < weeks]
    r = spec["random"]
    half = weeks // 2
    out: list[dict] = []
    spans = [(r["first_week"], half - 1)] * r["events_year1"]
    spans += [(half, weeks - 3)] * r["events_year2"]
    for lo, hi in spans:
        for _ in range(200):
            t = r["templates"][rng.integers(len(r["templates"]))]
            start = int(rng.integers(lo, hi - r["duration"][0] + 1))
            end = min(start + int(rng.integers(r["duration"][0], r["duration"][1] + 1)) - 1, hi)
            gap = r["min_gap_weeks"]
            if any(start <= e["end_week"] + gap and end >= e["start_week"] - gap for e in out):
                continue
            out.append(
                {
                    "start_week": start,
                    "end_week": end,
                    "affected_group": str(rng.choice(t["groups"])),
                    "change": t["change"],
                    "strength": round(float(rng.uniform(*t["strength"])), 3),
                }
            )
            break
    return sorted(out, key=lambda e: e["start_week"])


def build_events(cfg, festivals, spec, rng) -> tuple[pd.DataFrame, dict]:
    """Return the planted_events table and each festival occurrence's strength."""
    weeks = cfg["data"]["weeks"]
    rows, strength = [], {}
    for w in festival_windows(cfg, festivals):
        s = max(0.4, float(rng.normal(1.0, spec["seasonal"]["year_to_year_sd"])))
        strength[(w.festival, w.anchor_week)] = s
        if w.anchor_week < weeks:
            rows.append(
                {
                    "start_week": w.first_week,
                    "end_week": min(w.last_week, weeks - 1),
                    "affected_group": "all",
                    "change": w.festival,
                    "strength": round(s, 3),
                    "kind": "seasonal",
                }
            )
    for e in unexpected_events(spec, cfg["data"]["events"], weeks, rng):
        rows.append({**e, "kind": "unexpected"})
    df = pd.DataFrame(rows).sort_values(["start_week", "kind"]).reset_index(drop=True)
    df["event_id"] = [f"E{i + 1:02d}" for i in range(len(df))]
    return df[COLUMNS], strength
