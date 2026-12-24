import numpy as np
import pandas as pd

from segmentpulse.config import week_cutoff
from segmentpulse.features.snapshot import Store, snapshot
from segmentpulse.segment.tracker import SegmentTracker


def _until(data, cutoff):
    """What a system would really have known at the cutoff."""
    o = data["orders"][data["orders"]["order_date"] <= cutoff].copy()
    late = ~(o["return_date"] <= cutoff)
    o.loc[late, "return_date"] = pd.NaT
    o.loc[late, "returned"] = False
    r = data["reviews"][data["reviews"]["review_date"] <= cutoff]
    return Store(data["customers"], o, r)


def test_snapshot_ignores_the_future(cfg, data, store):
    cut = week_cutoff(cfg, 40)
    full = snapshot(store, cut, 8)
    pd.testing.assert_frame_equal(full, snapshot(_until(data, cut), cut, 8))


def test_pipeline_results_do_not_depend_on_future_rows(cfg, data, store):
    """Segments and weekly counts for week 12 are the same with later data deleted."""
    cut = week_cutoff(cfg, 12)
    a, b = SegmentTracker(cfg).fit(store), SegmentTracker(cfg)
    known = _until(data, cut)
    b.fit(known)
    for w in range(8, 13):
        ra, rb = a.step(store, w), b.step(known, w)
    pd.testing.assert_series_equal(ra.labels, rb.labels)
    for metric, segs in ra.observed.items():
        for s, (counts, total) in segs.items():
            np.testing.assert_array_equal(counts, rb.observed[metric][s][0])
            assert np.isclose(total, rb.observed[metric][s][1])


def test_truth_never_reaches_the_pipeline(store, cfg):
    assert "true_archetype" not in store.customers
    assert "true_archetype" not in snapshot(store, week_cutoff(cfg, 20), 8)


def test_values_match_a_hand_calculation():
    customers = pd.DataFrame(
        {
            "customer_id": ["A", "B"], "signup_date": pd.Timestamp("2024-01-01"), "city_tier": 1,
            "age_band": "25-34", "acquisition_channel": "google", "true_archetype": "x",
        }
    )  # fmt: skip
    day = pd.Timestamp
    orders = pd.DataFrame(
        {
            "order_id": ["1", "2", "3"], "customer_id": ["A", "A", "A"],
            "order_date": [day("2024-06-01"), day("2024-07-01"), day("2024-07-10")],
            "category": ["home", "home", "gifts"], "amount": [999.0, 100.0, 300.0],
            "discount_pct": [0.0, 10.0, 20.0], "payment_mode": ["cod", "cod", "upi"],
            "returned": [False, True, False],
            "return_date": [pd.NaT, day("2024-07-20"), pd.NaT],
        }
    )  # fmt: skip
    reviews = pd.DataFrame(
        {
            "review_id": [],
            "customer_id": [],
            "review_date": pd.to_datetime([]),
            "rating": [],
            "text": [],
        }
    )
    s = snapshot(Store(customers, orders, reviews), day("2024-07-14"), 2)
    assert len(s) == 1  # B never ordered; the June order is outside the window
    row = s.iloc[0]
    assert (row["order_count"], row["total_spend"], row["recency_days"]) == (2, 400, 4)
    assert (row["cod_share"], row["discount_pct"], row["category_count"]) == (0.5, 15, 2)
    assert row["return_rate"] == 0  # the return happens on 20 July, after the cutoff
    assert row["has_review"] == 0 and np.isnan(row["avg_rating"])
