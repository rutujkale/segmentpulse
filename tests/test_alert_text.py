"""The alert says only what is true about the calendar that week."""

import copy

import pytest
from test_drift import _record

from segmentpulse.alerts.slack import format_alert
from segmentpulse.calendar import Window
from segmentpulse.config import load_config
from segmentpulse.drift.agent import Incidents
from segmentpulse.drift.detector import DriftDetector


def _text(festival, running, last_year):
    row = {
        "segment_id": "SEG-001", "metric": "cod_share", "before": 0.4, "after": 0.6, "psi": 0.2,
        "relative_change": 0.5, "festival": festival, "festival_running": running,
        "last_year_change": last_year,
    }  # fmt: skip
    decision = {"main": row, "week": 81, "metric": "cod_share", "direction": "up"}
    return format_alert({**decision, "segments": ["SEG-001"]}, {"SEG-001": "Regulars"})


@pytest.mark.parametrize(
    ("festival", "running", "last_year", "expected"),
    [
        (None, None, None, "No festival is running or has just ended."),
        ("ipl", "ipl", 0.05, "Festival running: IPL. The change is +50%, against +5%"),
        ("holi", None, 0.05, "Festival ended recently: Holi. The change is +50%, against +5%"),
        ("holi", None, None, "There is no earlier year to compare with."),
        ("holi", None, 0.0, "with no similar change at that time last year."),
        ("diwali, ipl", "ipl", 0.05, "running: IPL. Festival ended recently: Diwali."),
    ],
)
def test_festival_line(festival, running, last_year, expected):
    assert expected in _text(festival, running, last_year)


def test_an_ended_festival_is_not_called_running():
    """The detector still names a festival for six weeks after it ends."""
    windows = [Window("holi", 14, 15, 15)]
    cfg = copy.deepcopy(load_config())
    det, inc, alerts = DriftDetector(cfg, windows), Incidents(cfg), []
    for week, cod in enumerate([0.4] * 18 + [0.7] * 2):
        for d in inc.step(week, det.step(_record(week, cod))):
            alerts += [d] if d["action"] == "alert" else []
    assert len(alerts) == 1 and alerts[0]["week"] > 15
    assert alerts[0]["main"]["festival"] == "holi"
    assert "Festival ended recently: Holi" in format_alert(alerts[0], {})
