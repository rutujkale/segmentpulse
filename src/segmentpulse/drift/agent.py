"""Drift agent: turns labelled drift rows into at most one alert per issue.

The agent does not detect anything. It groups rows, applies the cooldown, gathers
evidence, asks for wording and logs why it did or did not alert.
"""

from __future__ import annotations

from .seasonality import UNEXPECTED, UNVERIFIED


class Incidents:
    """One open incident per metric and direction, across segments.

    A courier failure hits several segments at once. That is one issue, so it is one alert.
    When an alerted change reverses soon afterwards, that is logged as a recovery instead
    of raising a second alert.
    """

    def __init__(self, cfg: dict):
        self.p = cfg["drift"]
        self.open: dict = {}  # (metric, sign) -> state
        self.reviews: dict = {}  # (metric, sign) -> week last seen

    def step(self, week: int, rows: list[dict]) -> list[dict]:
        """Return a decision per issue seen this week."""
        groups: dict = {}
        for r in rows:
            if r["label"] == UNEXPECTED:
                sign = "up" if r["relative_change"] > 0 else "down"
                groups.setdefault((r["metric"], sign), []).append(r)
        decisions = []
        for key, found in groups.items():
            state = self.open.get(key)
            opposite = self.open.get((key[0], "down" if key[1] == "up" else "up"))
            recovering = (
                opposite is not None
                and opposite["alerted"]
                and week - opposite["last_seen"] <= self.p["recovery_weeks"]
            )
            if state is None or week - state["last_seen"] > self.p["cooldown_weeks"]:
                state = self.open[key] = {"streak": 0, "alerted": False}
            state["last_seen"] = week
            state["streak"] += 1
            found = sorted(found, key=lambda r: -(r["psi"] or abs(r["relative_change"])))
            if state["alerted"]:
                action, reason = "suppress", "already alerted; incident still open"
            elif recovering:
                action, reason = "recovery", "an alerted change is reversing"
            elif state["streak"] < self.p["confirm_weeks"]:
                action, reason = "wait", "waiting for a second week to confirm"
            else:
                state["alerted"] = True
                action, reason = "alert", "unexpected change with no open incident"
            decisions.append(
                {
                    "week": week,
                    "metric": key[0],
                    "direction": key[1],
                    "segments": [r["segment_id"] for r in found],
                    "action": action,
                    "reason": reason,
                    "main": found[0],
                }
            )
        return decisions + self._reviews(week, rows)

    def _reviews(self, week: int, rows: list[dict]) -> list[dict]:
        """Changes in a festival with no earlier year go on a review list, once per issue.

        They are too uncertain to interrupt anyone, but hiding them would hide real problems.
        """
        groups: dict = {}
        for r in rows:
            if r["label"] == UNVERIFIED:
                sign = "up" if r["relative_change"] > 0 else "down"
                groups.setdefault((r["metric"], sign), []).append(r)
        decisions = []
        for key, found in groups.items():
            alerted = any(
                s["alerted"] and week - s["last_seen"] <= self.p["cooldown_weeks"]
                for s in [self.open.get(key)]
                if s
            )
            seen = self.reviews.get(key)
            self.reviews[key] = week
            if alerted or (seen is not None and week - seen <= self.p["cooldown_weeks"]):
                continue
            found = sorted(found, key=lambda r: -(r["psi"] or abs(r["relative_change"])))
            decisions.append(
                {
                    "week": week,
                    "metric": key[0],
                    "direction": key[1],
                    "segments": [r["segment_id"] for r in found],
                    "action": "review",
                    "reason": "festival window with no earlier year to compare with",
                    "main": found[0],
                }
            )
        return decisions
