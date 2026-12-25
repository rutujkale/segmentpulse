import copy

import numpy as np
import pandas as pd
import pytest

from segmentpulse.calendar import Window
from segmentpulse.config import load_config
from segmentpulse.drift.agent import Incidents
from segmentpulse.drift.detector import DriftDetector
from segmentpulse.drift.metrics import psi, psi_noise_floor
from segmentpulse.drift.seasonality import classify
from segmentpulse.segment.tracker import METRICS, WeekRecord


def test_psi_known_value_and_symmetry():
    a, b = [500000, 500000], [600000, 400000]
    expected = 0.1 * np.log(1.2) + -0.1 * np.log(0.8)
    assert psi(a, b) == pytest.approx(expected, abs=1e-4)
    assert psi(a, b) == pytest.approx(psi(b, a))
    assert psi(a, a) == 0


def test_psi_survives_an_empty_bin():
    assert np.isfinite(psi([50, 50, 0], [40, 40, 20]))


def test_noise_floor_covers_random_samples():
    rng = np.random.default_rng(0)
    p = [0.3, 0.3, 0.2, 0.2]
    vals = [psi(rng.multinomial(400, p), rng.multinomial(200, p)) for _ in range(2000)]
    share_above = np.mean(np.array(vals) > psi_noise_floor(400, 200, 4))
    assert share_above < 0.02


WINDOWS = [Window("diwali", 15, 17, 17), Window("diwali", 65, 67, 68)]


def _classify(week, delta, history, windows=WINDOWS):
    return classify(week, "SEG-001", "order_value", delta, history, windows, 6, 0.75)[0]


def test_same_change_as_last_year_is_seasonal():
    history = {(17, "SEG-001", "order_value"): 0.30}
    assert _classify(67, 0.35, history) == "seasonal"


def test_much_larger_or_opposite_change_is_unexpected():
    history = {(w, "SEG-001", "order_value"): 0.10 for w in (16, 17, 18)}
    assert _classify(67, 0.60, history) == "unexpected"
    assert _classify(67, -0.10, history) == "unexpected"


def test_first_year_is_unverified_and_quiet_weeks_are_unexpected():
    assert _classify(17, 0.30, {}) == "seasonal_unverified"
    assert _classify(40, 0.30, {}) == "unexpected"


def test_falls_back_to_all_customers_when_segment_is_new():
    assert _classify(67, 0.30, {(17, "ALL", "order_value"): 0.25}) == "seasonal"


def _record(week, cod, n=1000):
    """A week in which only COD share can move."""
    obs = {}
    for m in METRICS:
        c = np.array([n * (1 - cod), n * cod]) if m == "cod_share" else np.array([n / 2, n / 2])
        obs[m] = {"SEG-001": (c, float(c[1])), "ALL": (c, float(c[1]))}
    empty = pd.DataFrame()
    return WeekRecord(week, None, {"SEG-001": n}, {}, empty, [], [], empty, obs)


def _run(cods, windows=(), **drift):
    cfg = copy.deepcopy(load_config())
    cfg["drift"].update(drift)
    det, inc = DriftDetector(cfg, list(windows)), Incidents(cfg)
    out = []
    for w, c in enumerate(cods):
        out += inc.step(w, det.step(_record(w, c)))
    return out


def test_steady_behaviour_raises_nothing():
    assert _run([0.4] * 20) == []


def test_one_shift_gives_exactly_one_alert_and_no_recovery_alert():
    decisions = _run([0.4] * 10 + [0.65] * 5 + [0.4] * 12)
    alerts = [d for d in decisions if d["action"] == "alert"]
    assert len(alerts) == 1
    assert alerts[0]["metric"] == "cod_share" and alerts[0]["direction"] == "up"
    assert 10 <= alerts[0]["week"] <= 11


def test_permanent_shift_becomes_the_new_normal():
    decisions = _run([0.4] * 10 + [0.65] * 40)
    assert sum(d["action"] == "alert" for d in decisions) == 1
    assert max(d["week"] for d in decisions) < 35


def test_small_segments_are_ignored():
    cfg = load_config()
    det = DriftDetector(cfg, [])
    rows = []
    for w, c in enumerate([0.4] * 10 + [0.9] * 3):
        rows += det.step(_record(w, c, n=60))
    assert all(r["label"] == "stable" for r in rows)


def test_end_of_an_unalerted_change_is_a_return_to_normal():
    """An elevated baseline that falls back to the usual level is not a new problem."""
    cfg = load_config()
    det = DriftDetector(cfg, [])
    rows = []
    for w, c in enumerate([0.4] * 20 + [0.6] * 5 + [0.4] * 3):
        det.flagged.clear()  # as if the first shift had never been labelled unexpected
        rows += det.step(_record(w, c))
    down = [
        r for r in rows if r["metric"] == "cod_share" and r["changed"] and r["after"] < r["before"]
    ]
    assert down and all(r["label"] == "returning" for r in down)


def test_festivals_are_matched_from_their_end_too():
    """Last year's season was shorter, so its end is found by counting back from the end."""
    windows = [Window("wedding", 18, 19, 24), Window("wedding", 68, 69, 77)]
    history = {(26, "SEG-001", "order_value"): -0.30}
    assert _classify(79, -0.35, history, windows) == "seasonal"


def test_a_change_that_undoes_the_last_one_is_a_recovery():
    """Too early for a usual level, so only the level before the last change can tell."""
    cfg = copy.deepcopy(load_config())
    det, rows = DriftDetector(cfg, []), []
    for w, c in enumerate([0.4] * 7 + [0.65] * 4 + [0.4] * 3):
        det.flagged.clear()
        rows += det.step(_record(w, c))
    down = [r for r in rows if r["metric"] == "cod_share" and r["changed"] and r["after"] < 0.6]
    down = [r for r in down if r["after"] < r["before"]]
    assert down and all(r["label"] == "returning" for r in down)


def test_a_change_past_the_old_level_is_still_a_problem():
    cods = [0.5] * 12 + [0.7] * 4 + [0.2] * 3
    alerts = [d for d in _run(cods, recovery_weeks=0) if d["action"] == "alert"]
    assert [d["direction"] for d in alerts] == ["up", "down"]


FIRST_FESTIVAL = [Window("diwali", 12, 13, 14)]


def test_first_festival_goes_to_the_review_list_once_and_never_alerts():
    decisions = _run([0.4] * 12 + [0.65] * 3 + [0.4] * 6, FIRST_FESTIVAL)
    assert not [d for d in decisions if d["action"] == "alert"]
    up = [d for d in decisions if d["action"] == "review" and d["direction"] == "up"]
    assert len(up) == 1 and 12 <= up[0]["week"] <= 13


def test_a_festival_that_is_over_does_not_excuse_a_new_problem():
    """Three weeks after the festival, a move away from the usual level is an alert."""
    cods = [0.4] * 17 + [0.65] * 3
    alerts = [d for d in _run(cods, FIRST_FESTIVAL) if d["action"] == "alert"]
    assert [d["direction"] for d in alerts] == ["up"]
    assert not [
        d for d in _run(cods, FIRST_FESTIVAL, aftermath_rule=False) if d["action"] == "alert"
    ]


def test_muting_hides_a_problem_during_a_festival():
    cods = [0.4] * 12 + [0.65] * 3
    assert _run(cods, FIRST_FESTIVAL, festival_logic="mute") == []
