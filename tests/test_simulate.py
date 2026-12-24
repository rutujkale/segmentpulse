import pandas as pd

from segmentpulse.calendar import festival_windows
from segmentpulse.config import load_festivals, to_week
from segmentpulse.simulate.generate import generate


def test_same_seed_same_data(cfg, data):
    again = generate(cfg, seed=7, events="demo")
    for name, df in data.items():
        pd.testing.assert_frame_equal(df, again[name])


def test_different_seed_different_data(cfg, data):
    assert len(generate(cfg, seed=8)["orders"]) != len(data["orders"])


def test_no_orders_before_signup(data):
    m = data["orders"].merge(data["customers"], on="customer_id")
    assert (m["order_date"] >= m["signup_date"]).all()


def test_diwali_peak_in_both_years(cfg, data):
    weekly = data["orders"].groupby([to_week(cfg, d) for d in data["orders"]["order_date"]]).size()
    for anchor in (17, 67):
        assert weekly[anchor - 1] > 1.5 * weekly[anchor - 7]


def test_every_main_festival_has_two_occurrences(cfg):
    windows = festival_windows(cfg, load_festivals())
    for name in load_festivals():
        assert sum(w.festival == name for w in windows) == 2


def test_random_events_do_not_overlap(cfg):
    ev = generate(cfg, seed=3, events="random")["planted_events"]
    ev = ev[ev["kind"] == "unexpected"].sort_values("start_week")
    assert (ev["start_week"].to_numpy()[1:] > ev["end_week"].to_numpy()[:-1]).all()
