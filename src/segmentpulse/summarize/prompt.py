"""What the model sees: aggregated statistics only. No names, IDs or raw review text."""

from __future__ import annotations

import json

SYSTEM = """You write short weekly notes about customer segments for a CRM manager at an \
Indian D2C brand.

Use only the JSON you are given. Every number you write must appear in it (shares may be \
written as percentages). Describe what changed, not why: the data does not contain causes. \
If drift_label is "seasonal", say the change matches the same festival last year. If it is \
"seasonal_unverified", say there is no earlier year to compare with. If it is "returning", say \
the metric is moving back to its usual level. The suggested action is \
one check or step the manager can take this week. Write plain English, two short sentences \
for the summary and one for the action."""

SCHEMA = {
    "type": "object",
    "properties": {
        "segment_id": {"type": "string"},
        "name": {"type": "string"},
        "summary": {"type": "string"},
        "key_changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                    "from": {"type": "number"},
                    "to": {"type": "number"},
                },
                "required": ["metric", "from", "to"],
                "additionalProperties": False,
            },
        },
        "suggested_action": {"type": "string"},
    },
    "required": ["segment_id", "name", "summary", "key_changes", "suggested_action"],
    "additionalProperties": False,
}

LABELS = {
    "orders_per_customer": "weekly orders per customer",
    "order_value": "average order value",
    "cod_share": "COD share",
    "discount_pct": "average discount",
    "rating": "average rating",
    "returns": "return rate",
    "segment_size": "segment size",
}
SHARES = {"cod_share", "returns"}
CHECKS = {
    ("cod_share", "up"): "Check prepaid payment failures and any recent checkout change.",
    ("cod_share", "down"): "Check whether a prepaid offer or a COD limit went live.",
    ("rating", "down"): "Read this week's low-rated reviews and check courier performance.",
    ("rating", "up"): "Check which service change customers are responding to.",
    ("returns", "up"): "Check the most returned products and recent delivery damage.",
    ("returns", "down"): "Check that returns are still being recorded.",
    ("orders_per_customer", "down"): "Check competitor offers and stock for the usual products.",
    ("orders_per_customer", "up"): "Check that stock and delivery can keep up with demand.",
    ("order_value", "down"): "Check for price changes or missing high-value products.",
    ("order_value", "up"): "Check which products are driving the larger baskets.",
    ("discount_pct", "up"): "Check which coupons are being used and whether they stack.",
    ("discount_pct", "down"): "Check whether a regular coupon has expired.",
    ("segment_size", "up"): "Check where the new members came from on the Migration page.",
    ("segment_size", "down"): "Check where the members went on the Migration page.",
}


def festival_name(key: str) -> str:
    return key.replace("_", " ").title().replace("Ipl", "IPL")


def split_festivals(names: str | None, running: str | None) -> tuple[list[str], list[str]]:
    """Split a drift row's festivals into those running this week and those just ended."""
    now = running.split(", ") if running else []
    return now, [f for f in (names.split(", ") if names else []) if f not in now]


def segment_name(p: dict, population: dict) -> str:
    """A readable name from the profile, relative to all active customers that week."""
    place = "Metro" if p["tier1_share"] >= 0.5 else "Small-city" if p["tier1_share"] < 0.3 else ""
    traits = []
    if p["return_rate"] > max(0.3, 2 * population["return_rate"]):
        traits.append("frequent returners")
    if p["order_count"] > 1.35 * population["order_count"]:
        traits.append("regulars")
    if p["avg_order_value"] > 1.3 * population["avg_order_value"]:
        traits.append("big-basket buyers")
    if p["discount_pct"] > 1.3 * population["discount_pct"]:
        traits.append("deal seekers")
    if p["cod_share"] > 1.3 * population["cod_share"]:
        traits.append("COD payers")
    if not traits:
        few = p["order_count"] < 0.8 * population["order_count"]
        traits.append("occasional buyers" if few else "mainstream buyers")
    text = " ".join(x for x in (place, ", ".join(traits[:2])) if x)
    return text[0].upper() + text[1:]


def build_input(
    segment_id, name, week, profile: dict, changes: list[dict], label, festivals, themes
):
    """``changes`` are drift rows for this segment that passed their threshold.

    ``festivals`` holds two lists: those running this week and those that ended recently.
    """
    keep = [
        "customers", "order_count", "avg_order_value", "discount_pct", "cod_share",
        "return_rate", "avg_rating", "tier1_share",
    ]  # fmt: skip
    return {
        "segment_id": segment_id,
        "name": name,
        "week": int(week),
        "drift_label": label,
        "festivals_running": festivals[0],
        "festivals_ended_recently": festivals[1],
        "profile_last_8_weeks": {k: round(float(profile[k]), 2) for k in keep},
        "changes_vs_trailing_baseline": [
            {
                "metric": c["metric"],
                "from": round(float(c["before"]), 2),
                "to": round(float(c["after"]), 2),
                "psi": None if c["psi"] is None else round(float(c["psi"]), 2),
            }
            for c in changes
        ],
        "complaint_themes": themes,
    }


def user_message(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def show(metric: str, value: float) -> str:
    if metric in SHARES:
        return f"{100 * value:.0f}%"
    if metric == "discount_pct":
        return f"{value:.2f}%"
    if metric == "order_value":
        return f"Rs {value:.0f}"
    if metric == "segment_size":
        return f"{value:.0f} customers"
    return f"{value:.2f}"


def template(data: dict) -> dict:
    """Used without an API key, and whenever a model answer fails its checks."""
    p, changes = data["profile_last_8_weeks"], data["changes_vs_trailing_baseline"]
    first = (
        f"This segment has {p['customers']:,.0f} customers, who placed {p['order_count']:.1f} "
        f"orders each on average in the last eight weeks. {100 * p['cod_share']:.0f}% of an "
        "average customer's orders were COD."
    )
    if changes:
        c = changes[0]
        note = {
            "seasonal": "in line with the same festival last year",
            "seasonal_unverified": "in or just after a festival with no earlier year to compare with",
            "returning": "back towards its usual level",
            "unexpected": "which the festival calendar does not explain",
        }.get(data["drift_label"], "")
        second = (
            f"The {LABELS[c['metric']]} moved from {show(c['metric'], c['from'])} to "
            f"{show(c['metric'], c['to'])}, {note}."
        )
        action = CHECKS[(c["metric"], "up" if c["to"] >= c["from"] else "down")]
        if data["drift_label"] == "seasonal":
            action = "No action needed; plan stock and support as for last year's festival."
        elif data["drift_label"] == "returning":
            action = "No action needed; confirm next week that the level holds."
    else:
        second, action = "No significant change this week.", "No action needed."
    return {
        "segment_id": data["segment_id"],
        "name": data["name"],
        "summary": f"{first} {second}",
        "key_changes": [{k: c[k] for k in ("metric", "from", "to")} for c in changes],
        "suggested_action": action,
    }
