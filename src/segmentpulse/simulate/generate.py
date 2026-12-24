"""Build all four raw tables from one seed."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ..config import load_events, load_festivals, week_cutoff
from .customers import make_customers
from .events import build_events
from .orders import make_orders
from .reviews import make_reviews


def generate(cfg: dict, seed: int | None = None, events: str | None = None) -> dict:
    cfg = copy.deepcopy(cfg)
    if events:
        cfg["data"]["events"] = events
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    festivals, spec = load_festivals(), load_events()
    weeks = cfg["data"]["weeks"]
    planted, strengths = build_events(cfg, festivals, spec, rng)
    customers = make_customers(cfg["data"]["customers"], weeks, cfg["start_date"], rng)
    orders = make_orders(cfg, customers, festivals, spec, strengths, planted, rng)
    last_day = week_cutoff(cfg, weeks - 1)
    reviews = make_reviews(orders, last_day, rng)
    orders = orders.drop(columns=["_bad", "_courier"])
    # A return that has not happened by the end of the data is not known yet.
    future = orders["return_date"] > last_day
    orders.loc[future, "return_date"] = pd.NaT
    orders.loc[future, "returned"] = False
    return {
        "customers": customers,
        "orders": orders,
        "reviews": reviews,
        "planted_events": planted,
    }
