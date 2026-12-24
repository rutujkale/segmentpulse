"""Is a change seasonal? Compare with the same festival a year earlier."""

from __future__ import annotations

from ..calendar import active_windows, previous_occurrence

STABLE, SEASONAL = "stable", "seasonal"
UNVERIFIED, UNEXPECTED = "seasonal_unverified", "unexpected"
RETURNING = "returning"  # the metric is moving back to its usual level


def classify(week, segment, metric, delta, history, windows, echo_weeks, tolerance):
    """Label a change that is already known to be significant.

    ``history[(week, segment, metric)]`` holds past relative changes. Weeks are matched
    relative to the festival start and also relative to its end, because festival dates move
    and seasons such as weddings or the IPL differ in length from year to year. Returns
    (label, festival, last year's change).
    """
    active = active_windows(windows, week, echo_weeks)
    if not active:
        return UNEXPECTED, None, None
    checked, last_seen = False, None
    for w in active:
        prev = previous_occurrence(windows, w)
        if prev is None:
            continue
        same_weeks = {prev.anchor_week + (week - w.anchor_week) + i for i in (-1, 0, 1)}
        same_weeks |= {prev.last_week + (week - w.last_week) + i for i in (-1, 0, 1)}
        own, overall = (
            [history[(x, key, metric)] for x in same_weeks if (x, key, metric) in history]
            for key in (segment, "ALL")
        )
        found = own or overall
        if not found:
            continue
        checked = True
        aligned = [d for d in found if d * delta > 0]
        best = max(aligned, key=abs) if aligned else 0.0
        if last_seen is None or abs(best) > abs(last_seen):
            last_seen = best
        if abs(delta) <= (1 + tolerance) * abs(best):
            return SEASONAL, w.festival, best
    names = ", ".join(w.festival for w in active)
    return (UNEXPECTED if checked else UNVERIFIED), names, last_seen
