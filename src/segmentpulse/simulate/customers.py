"""Customers from six overlapping archetypes."""

from __future__ import annotations

import numpy as np
import pandas as pd

ARCHETYPES = [
    "tier2_value_seekers",
    "metro_loyalists",
    "festive_only",
    "wedding_buyers",
    "at_risk",
    "new_explorers",
]
SHARES = np.array([0.27, 0.22, 0.14, 0.09, 0.13, 0.15])
AGE_BANDS = ["18-24", "25-34", "35-44", "45+"]
CHANNELS = ["instagram", "google", "marketplace", "referral", "offline"]

CITY = np.array(
    [
        [0.12, 0.53, 0.35],
        [0.72, 0.21, 0.07],
        [0.38, 0.38, 0.24],
        [0.45, 0.35, 0.20],
        [0.36, 0.38, 0.26],
        [0.45, 0.35, 0.20],
    ]
)
AGE = np.array(
    [
        [0.27, 0.38, 0.22, 0.13],
        [0.12, 0.46, 0.28, 0.14],
        [0.12, 0.33, 0.33, 0.22],
        [0.12, 0.50, 0.23, 0.15],
        [0.22, 0.38, 0.25, 0.15],
        [0.42, 0.38, 0.13, 0.07],
    ]
)
CHANNEL = np.array(
    [
        [0.28, 0.18, 0.34, 0.10, 0.10],
        [0.22, 0.32, 0.14, 0.24, 0.08],
        [0.20, 0.26, 0.30, 0.12, 0.12],
        [0.32, 0.26, 0.14, 0.16, 0.12],
        [0.30, 0.24, 0.26, 0.10, 0.10],
        [0.46, 0.22, 0.16, 0.11, 0.05],
    ]
)


def _pick(rng, probs, labels):
    cum = probs.cumsum(axis=1)
    idx = (rng.random(len(probs))[:, None] > cum[:, :-1]).sum(axis=1)
    return np.asarray(labels)[idx]


def make_customers(n: int, weeks: int, start_date, rng: np.random.Generator) -> pd.DataFrame:
    arch = rng.choice(len(ARCHETYPES), size=n, p=SHARES)
    # Most customers joined in the 18 months before week 0; the rest join as time passes.
    joined_before = rng.random(n) < 0.70
    days = np.where(joined_before, -rng.integers(1, 540, n), rng.integers(0, 7 * weeks - 14, n))
    # Explorers are recent signups by definition, so they arrive evenly over the period.
    explorer = arch == ARCHETYPES.index("new_explorers")
    days = np.where(explorer, rng.integers(-120, 7 * weeks - 14, n), days)
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "signup_date": pd.Timestamp(start_date) + pd.to_timedelta(days, unit="D"),
            "city_tier": _pick(rng, CITY[arch], [1, 2, 3]),
            "age_band": _pick(rng, AGE[arch], AGE_BANDS),
            "acquisition_channel": _pick(rng, CHANNEL[arch], CHANNELS),
            "true_archetype": np.asarray(ARCHETYPES)[arch],
        }
    )
