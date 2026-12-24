"""Orders: customer habits x life stage x festival effects x unexpected events."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..calendar import festival_windows
from .customers import ARCHETYPES

CATEGORIES = ["personal_care", "fashion", "home", "electronics", "grocery", "gifts", "jewellery"]
CATEGORY_PRICE = np.array([0.8, 1.1, 1.2, 2.0, 0.6, 1.0, 2.4])

#                      value  metro  festive wedding risk  explorer
BASE_RATE = np.array([0.25, 0.50, 0.025, 0.09, 0.36, 0.30])  # orders per week
BASE_AMOUNT = np.array([520, 1150, 1000, 1900, 720, 430])
BASE_COD = np.array([0.60, 0.13, 0.36, 0.28, 0.40, 0.38])
BASE_DISCOUNT = np.array([26, 7, 20, 12, 15, 17])
BASE_RETURN = np.array([0.09, 0.05, 0.07, 0.09, 0.15, 0.10])
CATEGORY_MIX = np.array(
    [
        [5, 4, 3, 1, 4, 1, 0.3],
        [6, 4, 3, 2, 5, 1, 0.4],
        [1, 4, 4, 3, 1, 5, 2.0],
        [1, 5, 2, 1, 0.5, 3, 5.0],
        [4, 4, 3, 2, 3, 1, 0.4],
        [4, 4, 4, 3, 4, 3, 1.0],
    ]
)


def _window_intensity(windows, weeks, start_date, festivals):
    """Share of each week's days that fall in each festival window."""
    days = np.arange(weeks * 7)
    out = {}
    for w in windows:
        spec = festivals[w.festival]
        occ = next(
            o
            for o in spec["occurrences"]
            if (pd.Timestamp(o["start"]) - start_date).days // 7 == w.anchor_week
        )
        lo = (pd.Timestamp(occ["start"]) - start_date).days - 7 * spec["lead_weeks"]
        hi = (pd.Timestamp(occ["end"]) - start_date).days
        out[w] = ((days >= lo) & (days <= hi)).reshape(weeks, 7).mean(axis=1)
    return out


def make_orders(cfg, customers, festivals, spec, strengths, events, rng) -> pd.DataFrame:
    n, weeks = len(customers), cfg["data"]["weeks"]
    start = pd.Timestamp(cfg["start_date"])
    arch = customers["true_archetype"].map({a: i for i, a in enumerate(ARCHETYPES)}).to_numpy()

    # Customer habits. Some customers behave partly like another archetype.
    other = rng.integers(0, len(ARCHETYPES), n)
    blend = np.where(rng.random(n) < 0.25, rng.uniform(0.2, 0.6, n), 0.0)

    def mix(base):
        return (1 - blend) * base[arch] + blend * base[other]

    rate_c = mix(BASE_RATE) * rng.lognormal(-0.10, 0.45, n)
    amount_c = np.exp(mix(np.log(BASE_AMOUNT)) + rng.normal(0, 0.35, n))
    cod_logit = np.log(mix(BASE_COD) / (1 - mix(BASE_COD))) + rng.normal(0, 0.9, n)
    discount_c = np.clip(mix(BASE_DISCOUNT) + rng.normal(0, 5, n), 0, 45)
    return_c = np.clip(mix(BASE_RETURN) * rng.lognormal(0, 0.4, n), 0, 0.6)
    cats = CATEGORY_MIX[arch] * rng.gamma(1.2, 1.0, (n, len(CATEGORIES)))
    cats /= cats.sum(axis=1, keepdims=True)

    # Life stage.
    t = np.arange(weeks)
    signup_week = ((customers["signup_date"] - start).dt.days // 7).to_numpy()
    age = t[None, :] - signup_week[:, None]
    rate = rate_c[:, None] * (age >= 0)
    explorer = arch == ARCHETYPES.index("new_explorers")
    rate[explorer] *= np.exp(-np.maximum(age[explorer] - 16, 0) / 10)
    risk = arch == ARCHETYPES.index("at_risk")
    onset = rng.integers(-8, weeks, n)  # decline starts at a different time for each customer
    decline = np.maximum(t[None, :] - np.maximum(onset, signup_week)[:, None], 0)
    rate[risk] *= np.maximum(np.exp(-decline[risk] / 14), 0.06)

    amount_mult = np.ones((len(ARCHETYPES), weeks))
    cod_add = np.zeros((len(ARCHETYPES), weeks))
    discount_add = np.zeros((len(ARCHETYPES), weeks))
    rate_mult = np.ones((len(ARCHETYPES), weeks))

    windows = [w for w in festival_windows(cfg, festivals) if w.first_week < weeks]
    for w, inten in _window_intensity(windows, weeks, start, festivals).items():
        level = inten * strengths[(w.festival, w.anchor_week)]
        eff = spec["seasonal"]["effects"][w.festival]
        for a, name in enumerate(ARCHETYPES):
            e = eff.get(name, eff["default"])
            rate_mult[a] *= 1 + (e.get("rate", 1) - 1) * level
            amount_mult[a] *= 1 + (e.get("amount", 1) - 1) * level
            cod_add[a] += e.get("cod", 0) * level
            discount_add[a] += e.get("discount", 0) * level

    for e in events[events["kind"] == "unexpected"].itertuples():
        group = slice(None) if e.affected_group == "all" else ARCHETYPES.index(e.affected_group)
        wk = slice(e.start_week, e.end_week + 1)
        if e.change == "orders_down":
            rate_mult[group, wk] *= 1 - e.strength
        elif e.change == "basket_down":
            amount_mult[group, wk] *= 1 - e.strength
        elif e.change == "cod_share_up":
            cod_add[group, wk] += e.strength
        elif e.change == "discount_up":
            discount_add[group, wk] += e.strength

    counts = rng.poisson(np.minimum(rate * rate_mult[arch], 4.0))
    c, wk = np.nonzero(counts)
    reps = counts[c, wk]
    c, wk = np.repeat(c, reps), np.repeat(wk, reps)
    m = len(c)
    day = wk * 7 + rng.integers(0, 7, m)
    date = start + pd.to_timedelta(day, unit="D")
    late = date.to_numpy() < customers["signup_date"].to_numpy()[c]
    keep = ~late
    c, wk, date, m = c[keep], wk[keep], date[keep], int(keep.sum())
    a = arch[c]

    cat = (rng.random(m)[:, None] > cats[c].cumsum(axis=1)[:, :-1]).sum(axis=1)
    amount = amount_c[c] * CATEGORY_PRICE[cat] * amount_mult[a, wk] * rng.lognormal(0, 0.4, m)
    p_cod = np.clip(1 / (1 + np.exp(-cod_logit[c])) + cod_add[a, wk], 0.01, 0.97)
    is_cod = rng.random(m) < p_cod
    card = rng.random(m) < np.array([0.12, 0.45, 0.30, 0.45, 0.25, 0.20])[a]
    discount = np.clip(discount_c[c] + discount_add[a, wk] + rng.normal(0, 6, m), 0, 70)
    discount = np.where(rng.random(m) < 0.15, 0, np.round(discount / 5) * 5)

    orders = pd.DataFrame(
        {
            "customer_id": customers["customer_id"].to_numpy()[c],
            "order_date": date,
            "category": np.asarray(CATEGORIES)[cat],
            "amount": np.round(np.maximum(amount * (1 - discount / 100), 49), 0),
            "discount_pct": discount,
            "payment_mode": np.where(is_cod, "cod", np.where(card, "card", "upi")),
        }
    )

    # Service quality decides returns and reviews together.
    p_bad = np.array([0.17, 0.08, 0.12, 0.13, 0.30, 0.16])[a]
    for e in events[events["change"] == "complaints_up"].itertuples():
        hit = (wk >= e.start_week) & (wk <= e.end_week)
        if e.affected_group != "all":
            hit &= a == ARCHETYPES.index(e.affected_group)
        p_bad = np.where(hit, np.minimum(p_bad + e.strength, 0.95), p_bad)
    orders["_bad"] = rng.random(m) < p_bad
    orders["_courier"] = False
    for e in events[events["change"] == "complaints_up"].itertuples():
        orders.loc[(wk >= e.start_week) & (wk <= e.end_week), "_courier"] = True
    returned = rng.random(m) < np.clip(return_c[c] * np.where(orders["_bad"], 2.2, 0.8), 0, 0.8)
    orders["returned"] = returned
    delay = pd.to_timedelta(rng.integers(3, 13, m), unit="D")
    orders["return_date"] = (orders["order_date"] + delay).where(returned)

    orders = orders.sort_values(["order_date", "customer_id"], kind="stable")
    orders = orders.reset_index(drop=True)
    orders.insert(0, "order_id", [f"O{i:06d}" for i in range(m)])
    return orders
