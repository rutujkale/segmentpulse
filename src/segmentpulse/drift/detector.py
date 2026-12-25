"""Weekly drift checks per segment and metric. Plain statistics, no LLM."""

from __future__ import annotations

import numpy as np

from ..calendar import active_windows
from ..segment.tracker import METRICS, RETURN_LAG_DAYS, WeekRecord
from .metrics import psi, psi_noise_floor
from .seasonality import RETURNING, SEASONAL, STABLE, UNEXPECTED, UNVERIFIED, classify


class DriftDetector:
    """Feed WeekRecords in order. ``step`` returns one row per segment and metric."""

    def __init__(self, cfg: dict, windows):
        self.p, self.windows = cfg["drift"], windows
        self.obs: dict[int, dict] = {}
        self.sizes: dict[int, dict] = {}
        self.flagged: set = set()  # (week, segment, metric) labelled unexpected
        self.history: dict = {}  # (week, segment, metric) -> relative change
        self.last_move: dict = {}  # (segment, metric) -> latest change: week, before, sign

    def _baseline_weeks(self, week, seg, metric, source):
        """Latest clean weeks before the recent window.

        Weeks inside an open incident are skipped, otherwise the problem would become
        its own baseline and the recovery would raise a second alert. After
        ``lookback_weeks`` with no clean baseline, the new level is accepted as normal.
        """
        p = self.p
        last = week - p["recent_weeks"]
        weeks = [w for w in range(last, last - p["lookback_weeks"], -1) if w in source]
        clean = [w for w in weeks if (w, seg, metric) not in self.flagged]
        chosen = clean if len(clean) >= p["baseline_weeks"] else weeks
        return chosen[: p["baseline_weeks"]]

    def step(self, rec: WeekRecord) -> list[dict]:
        p, t = self.p, rec.week
        if rec.observed:
            self.obs[t] = rec.observed
        self.sizes[t] = rec.sizes
        recent = [w for w in range(t - p["recent_weeks"] + 1, t + 1) if w in self.obs]
        if len(recent) < p["recent_weeks"]:
            return []
        rows = []
        for seg in [*rec.sizes, "ALL"]:
            for metric in METRICS:
                rows.append(self._behaviour(t, seg, metric, recent))
            rows.append(self._size(t, seg))
        rows = [r for r in rows if r is not None]
        for r in rows:
            r["migration_rate"] = rec.migration.get(r["segment_id"])
            self.history[(t, r["segment_id"], r["metric"])] = r["relative_change"]
            self._label(r)
        # Exclude the week before too: the recent window that raised the flag covers it.
        for r in rows:
            if r["label"] == UNEXPECTED:
                for w in range(t - p["recent_weeks"] + 1, t + 1):
                    self.flagged.add((w, r["segment_id"], r["metric"]))
        return [r for r in rows if r["segment_id"] != "ALL"]

    def _usual_level(self, t, seg, metric) -> float | None:
        """Median weekly value over the past half year, excluding the recent window."""
        last = t - self.p["recent_weeks"]
        values = []
        for w in range(last, last - self.p["usual_weeks"], -1):
            if metric == "segment_size":
                size = self.sizes.get(w, {}).get(seg)
                values += [size] if size else []
            elif w in self.obs and seg in self.obs[w][metric]:
                counts, total = self.obs[w][metric][seg]
                values += [total / counts.sum()] if counts.sum() else []
        return float(np.median(values)) if len(values) >= self.p["usual_weeks"] / 3 else None

    def _is_returning(self, r) -> bool:
        """True if the change ends much closer to the usual level than it started.

        The end of a problem or a season is a change, but not one that needs an alert.
        """
        usual = self._usual_level(r["week"], r["segment_id"], r["metric"])
        if usual is None or not self.p["returning_ratio"]:
            return False
        return abs(r["after"] - usual) < self.p["returning_ratio"] * abs(r["before"] - usual)

    def _behaviour(self, t, seg, metric, recent):
        p = self.p
        base = self._baseline_weeks(t, seg, metric, self.obs)
        if len(base) < p["baseline_weeks"]:
            return None

        def pool(weeks):
            found = [self.obs[w][metric][seg] for w in weeks if seg in self.obs[w][metric]]
            if not found:
                return None, 0.0, 0.0
            counts = np.sum([f[0] for f in found], axis=0)
            return counts, sum(f[1] for f in found), counts.sum()

        e, e_sum, n = pool(base)
        a, a_sum, m = pool(recent)
        if min(n, m) < p["min_observations"]:
            return None
        before, after = e_sum / n, a_sum / m
        value = psi(e, a)
        floor = p["noise_multiplier"] * psi_noise_floor(n, m, len(e))
        return {
            "week": t,
            "segment_id": seg,
            "metric": metric,
            "before": before,
            "after": after,
            "relative_change": (after - before) / max(abs(before), 1e-9),
            "psi": value,
            "threshold": max(p["psi_alert"], floor),
            "changed": value > max(p["psi_alert"], floor),
        }

    def _size(self, t, seg):
        base = self._baseline_weeks(t, seg, "segment_size", self.sizes)
        if len(base) < self.p["baseline_weeks"]:
            return None

        def size(w):
            s = self.sizes[w]
            return sum(s.values()) if seg == "ALL" else s.get(seg, 0)

        before, after = float(np.mean([size(w) for w in base])), float(size(t))
        change = (after - before) / max(before, 1.0)
        return {
            "week": t,
            "segment_id": seg,
            "metric": "segment_size",
            "before": before,
            "after": after,
            "relative_change": change,
            "psi": None,
            "threshold": self.p["size_change_alert"],
            "changed": abs(change) > self.p["size_change_alert"],
        }

    def _label(self, r):
        p = self.p
        # "festival" also names festivals that ended up to six weeks ago, because their end is
        # still in the baseline. "festival_running" names only those under way this week.
        r["festival"], r["festival_running"], r["last_year_change"] = None, None, None
        too_small = self.sizes[r["week"]].get(r["segment_id"], 0) < p["min_segment_size"]
        if not r["changed"] or (too_small and r["segment_id"] != "ALL"):
            r["label"] = STABLE
        elif not p["festival_logic"]:
            r["label"] = UNEXPECTED
        elif p["festival_logic"] == "mute":  # baseline: ignore everything near a festival
            muted = active_windows(self.windows, r["week"], p["mute_echo_weeks"])
            r["label"] = SEASONAL if muted else UNEXPECTED
        else:
            echo = p["baseline_weeks"] + p["recent_weeks"]
            r["label"], r["festival"], r["last_year_change"] = classify(
                r["week"], r["segment_id"], r["metric"], r["relative_change"],
                self.history, self.windows, echo, p["seasonal_tolerance"],
            )  # fmt: skip
        if r["festival"]:
            now = {w.festival for w in active_windows(self.windows, r["week"])}
            running = [f for f in r["festival"].split(", ") if f in now]
            r["festival_running"] = ", ".join(running) or None
        if r["label"] == UNVERIFIED and p["aftermath_rule"] and self._festival_is_over(r):
            # A festival that has ended can explain a return to normal, but not a move away.
            r["label"] = UNEXPECTED
        if r["label"] == UNEXPECTED and (self._is_returning(r) or self._is_reversal(r)):
            r["label"] = RETURNING
        if r["changed"]:
            self._remember_move(r)

    def _remember_move(self, r):
        """Keep the level a change started from, for as long as it lasts."""
        key, sign = (r["segment_id"], r["metric"]), np.sign(r["relative_change"])
        last = self.last_move.get(key)
        if last and last["sign"] == sign and r["week"] - last["week"] <= self.p["cooldown_weeks"]:
            last["week"] = r["week"]
        elif r["label"] != RETURNING:
            self.last_move[key] = {"week": r["week"], "before": r["before"], "sign": sign}

    def _is_reversal(self, r) -> bool:
        """True if this undoes a recent change and ends near the level that one started from.

        Unlike the usual level, this also works early on and for segments whose level
        swings a lot over half a year.
        """
        last = self.last_move.get((r["segment_id"], r["metric"]))
        if last is None or last["sign"] == np.sign(r["relative_change"]):
            return False
        if r["week"] - last["week"] > self.p["reversal_weeks"]:
            return False
        gap = abs(r["before"] - last["before"])
        return abs(r["after"] - last["before"]) < self.p["returning_ratio"] * gap

    def _festival_is_over(self, r) -> bool:
        """True if the recent weeks hold no festival activity and the usual level is known."""
        if r["metric"] == "segment_size":  # built on eight weeks, so it reacts late
            return False
        lag = RETURN_LAG_DAYS // 7 if r["metric"] == "returns" else 0
        reach = self.p["recent_weeks"] - 1 + lag
        if active_windows(self.windows, r["week"], reach):
            return False
        return self._usual_level(r["week"], r["segment_id"], r["metric"]) is not None
