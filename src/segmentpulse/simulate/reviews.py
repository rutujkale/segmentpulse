"""Short English and Hinglish reviews built from fragments."""

from __future__ import annotations

import numpy as np
import pandas as pd

GOOD = [
    "bahut accha product hai", "quality mast hai", "loved it", "very happy with the quality",
    "value for money", "paisa vasool", "exactly as shown", "ekdum sahi cheez hai",
    "good product", "will buy again", "sabko pasand aaya", "superb quality",
    "delivery time pe mil gayi", "fast delivery", "packing was neat", "colour bhi same hai",
    "discount mein accha mil gaya", "gift ke liye perfect", "family ko pasand aaya",
    "easy to use", "material accha hai", "worth the price",
]  # fmt: skip
MIXED = [
    "theek hai", "okay product", "average quality", "price thoda zyada hai",
    "delivery late thi but product accha hai", "not bad", "kaam chal jayega",
    "size thoda chota hai", "expected better packing", "photo se thoda alag hai",
]  # fmt: skip
BAD = {
    "delivery": [
        "delivery bahut late thi", "order abhi tak nahi aaya", "courier wale ne call hi nahi kiya",
        "delivered after two weeks", "tracking not updating", "parcel galat address pe gaya",
        "delivery boy was rude", "bohot wait karna pada",
    ],
    "quality": [
        "quality bekar hai", "ek din mein toot gaya", "material is very cheap",
        "colour faded after one wash", "duplicate product lag raha hai", "stopped working",
    ],
    "packaging": [
        "box tuta hua aaya", "packing was damaged", "seal open thi", "item leaked in the box",
    ],
    "refund": [
        "refund nahi mila abhi tak", "return pickup never came", "customer care jawab nahi deta",
        "paise wapas karo", "support is useless",
    ],
    "size_fit": ["size galat bheja", "wrong size received", "fitting bilkul sahi nahi hai"],
}  # fmt: skip
CATEGORY_NOUN = {
    "personal_care": ["face wash", "shampoo", "cream"], "fashion": ["kurta", "shirt", "dress"],
    "home": ["bedsheet", "lamp", "cookware"], "electronics": ["earbuds", "charger", "speaker"],
    "grocery": ["dry fruits", "masala", "tea"], "gifts": ["gift box", "hamper", "diya set"],
    "jewellery": ["earrings", "necklace", "bangles"],
}  # fmt: skip
THEMES = list(BAD)
NORMAL_MIX = np.array([0.30, 0.28, 0.12, 0.18, 0.12])
COURIER_MIX = np.array([0.68, 0.06, 0.13, 0.11, 0.02])


def make_reviews(orders: pd.DataFrame, last_day, rng: np.random.Generator) -> pd.DataFrame:
    bad = orders["_bad"].to_numpy()
    wrote = rng.random(len(orders)) < np.where(bad, 0.42, 0.24)
    o = orders[wrote].reset_index(drop=True)
    bad, n = bad[wrote], len(o)
    rating = np.where(
        bad, rng.choice([1, 2, 3], n, p=[0.45, 0.35, 0.20]),
        rng.choice([3, 4, 5], n, p=[0.12, 0.38, 0.50]),
    )  # fmt: skip
    courier = o["_courier"].to_numpy()
    texts = []
    u = rng.random((n, 4))
    for i, cat in enumerate(o["category"]):
        if bad[i]:
            theme = rng.choice(THEMES, p=COURIER_MIX if courier[i] else NORMAL_MIX)
            pool = BAD[theme]
        else:
            pool = MIXED if rating[i] == 3 else GOOD
        first = pool[int(u[i, 0] * len(pool))]
        nouns = CATEGORY_NOUN[cat]
        parts = [first]
        if u[i, 1] < 0.45:
            parts.insert(0, nouns[int(u[i, 1] / 0.45 * len(nouns))])
        if u[i, 2] < 0.35:  # a second, sometimes conflicting, opinion
            extra = MIXED if u[i, 3] < 0.5 else pool
            parts.append(extra[int(rng.integers(len(extra)))])
        texts.append(", ".join(parts).capitalize())
    out = pd.DataFrame(
        {
            "order_id": o["order_id"],
            "customer_id": o["customer_id"],
            "review_date": o["order_date"] + pd.to_timedelta(rng.integers(2, 10, n), unit="D"),
            "rating": rating.astype(int),
            "text": texts,
        }
    )
    out = out[out["review_date"] <= last_day]
    out = out.sort_values(["review_date", "order_id"], kind="stable").reset_index(drop=True)
    out.insert(0, "review_id", [f"R{i:06d}" for i in range(len(out))])
    return out
