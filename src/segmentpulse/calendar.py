"""Festival calendar in week numbers. The pipeline may use this: dates are public."""

from __future__ import annotations

from dataclasses import dataclass

from .config import to_week


@dataclass(frozen=True)
class Window:
    festival: str
    first_week: int  # includes the shopping lead-up
    anchor_week: int  # week of the festival start; relative weeks count from here
    last_week: int


def festival_windows(cfg: dict, festivals: dict) -> list[Window]:
    out = []
    for name, spec in festivals.items():
        for occ in spec["occurrences"]:
            anchor = to_week(cfg, occ["start"])
            first = anchor - spec["lead_weeks"]
            out.append(Window(name, first, anchor, to_week(cfg, occ["end"])))
    return sorted(out, key=lambda w: w.anchor_week)


def active_windows(windows: list[Window], week: int, echo_weeks: int = 0) -> list[Window]:
    """Windows covering ``week``. ``echo_weeks`` extends them past the festival.

    The echo matters because a trailing baseline still contains festival weeks
    after the festival ends, so the return to normal also looks like a change.
    """
    return [w for w in windows if w.first_week <= week <= w.last_week + echo_weeks]


def previous_occurrence(windows: list[Window], window: Window) -> Window | None:
    earlier = [
        w for w in windows if w.festival == window.festival and w.anchor_week < window.anchor_week
    ]
    return earlier[-1] if earlier else None
