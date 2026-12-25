"""Draw the README's main figure from the demo set and the stored results.

python -m evaluation.figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from segmentpulse.calendar import festival_windows
from segmentpulse.config import ROOT, SAMPLE, load_config, load_festivals

INK, MUTED, GRID, BAND = "#191919", "#666666", "#e8e8e8", "#f1f1f1"
GREY, AMBER, RED, BLUE = "#b5b5b5", "#f2a600", "#d03b3b", "#257de0"
METRICS = {
    "orders_per_customer": "Orders per customer", "order_value": "Order value",
    "cod_share": "COD share", "discount_pct": "Discount", "rating": "Rating", "returns": "Returns",
}  # fmt: skip
SHOWS_IN = {
    "orders_down": "orders_per_customer", "basket_down": "order_value", "complaints_up": "rating",
    "cod_share_up": "cod_share", "discount_up": "discount_pct",
}  # fmt: skip
NAMES = {"navratri_dussehra": "Navratri", "diwali": "Diwali", "wedding_season": "Weddings",
         "holi": "Holi", "ipl": "IPL", "raksha_bandhan": "Raksha\nBandhan"}  # fmt: skip
BARS = [
    ("SegmentPulse", "SegmentPulse", BLUE),
    ("Same detector, no segments", "No segments", GREY),
    ("Same detector, no calendar", "No calendar", GREY),
    ("Same detector, muted during festivals", "Muted at festivals", GREY),
    ("Textbook PSI 0.25, no calendar", "Textbook PSI", GREY),
]


def story(ax):
    log, dec, ev = (
        pd.read_parquet(SAMPLE / f"{n}.parquet")
        for n in ("drift_log", "decisions", "planted_events")
    )
    keys = list(METRICS)[::-1]
    first, last = int(log["week"].min()), int(log["week"].max())
    level = 0
    for w in festival_windows(load_config(), load_festivals()):
        if w.last_week < first or w.first_week > last:
            continue
        ax.axvspan(w.first_week, w.last_week + 1, color=BAND, lw=0, zorder=0)
        middle = (max(w.first_week, first) + w.last_week + 1) / 2
        ax.text(middle, len(keys) - 0.35 + 0.42 * (level % 3), NAMES[w.festival].replace("\n", " "),
                ha="center", color=MUTED, fontsize=8)  # fmt: skip
        level += 1
    quiet = log[log["changed"] & log["label"].isin(["seasonal", "returning"])]
    quiet = quiet[quiet["metric"].isin(keys)].drop_duplicates(["week", "metric"])
    ax.scatter(quiet["week"] + 0.5, quiet["metric"].map(keys.index), s=26, color=GREY, zorder=2)
    for action, color, marker, size in (("review", AMBER, "s", 46), ("alert", RED, "D", 80)):
        d = dec[(dec["action"] == action) & dec["metric"].isin(keys)]
        ax.scatter(d["week"] + 0.5, d["metric"].map(keys.index), s=size, color=color, marker=marker,
                   edgecolor="white", linewidth=1, zorder=4)  # fmt: skip
    for e in ev[ev["kind"] == "unexpected"].itertuples():
        y = keys.index(SHOWS_IN[e.change])
        ax.add_patch(Rectangle((e.start_week, y - 0.36), e.end_week + 1 - e.start_week, 0.72,
                               fill=False, ec=INK, lw=1.4, zorder=3))  # fmt: skip
    ax.set_yticks(range(len(keys)), [METRICS[k] for k in keys])
    ax.set_ylim(-0.6, len(keys) - 0.45)
    ax.set_xlim(first - 1, last + 2)
    starts = pd.Timestamp(load_config()["start_date"])
    ticks = pd.date_range("2024-10-01", "2026-04-01", freq="QS")
    ax.set_xticks([(t - starts).days / 7 for t in ticks], [f"{t:%b %Y}" for t in ticks])
    ax.grid(axis="y", color=GRID, lw=0.8)
    changed = log[log["changed"] & (log["label"] != "stable")]
    counts = dec["action"].value_counts()
    ax.set_title(
        f"One simulated shop, two years: {len(changed)} significant weekly changes, "
        f"{counts['alert']} alerts, {counts['review']} for review",
        loc="left", fontsize=11, color=INK, pad=54,
    )  # fmt: skip

    def dot(color, marker, size):
        return Line2D([], [], ls="", marker=marker, color=color, ms=size, mec="white")

    ax.legend(
        [dot(GREY, "o", 7), dot(AMBER, "s", 8), dot(RED, "D", 9), Patch(fill=False, ec=INK, lw=1.4)],
        ["Explained by the calendar", "First festival of its kind: review list", "Alert",
         "Planted problem"],
        loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=4, frameon=False, fontsize=9,
    )  # fmt: skip


def bars(ax, ci, key, title, scale, fmt):
    top = 1.18 * scale * max(ci[b[0]][key]["high"] for b in BARS)
    for i, (name, _, color) in enumerate(BARS):
        x = ci[name][key]
        v, low, high = (scale * x[k] for k in ("value", "low", "high"))
        ax.barh(-i, v, height=0.55, color=color)
        ax.plot([low, high], [-i, -i], color=INK, lw=1.2)
        ax.text(high + 0.02 * top, -i, fmt.format(v), va="center", fontsize=9, color=INK)
    ax.set_yticks([-i for i in range(len(BARS))], [b[1] for b in BARS])
    ax.set_xlim(0, top)
    ax.set_xticks([])
    ax.set_title(title, loc="left", fontsize=11, color=INK)


def main():
    path = ROOT / "docs" / "evaluation" / "results.json"
    ci = json.loads(path.read_text(encoding="utf-8"))["intervals"]
    one = json.loads((path.parent / "segments_value.json").read_text(encoding="utf-8"))
    ci["Same detector, no segments"] = one["intervals"]
    plt.rcParams.update({"text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "xtick.labelsize": 9, "ytick.labelsize": 9})  # fmt: skip
    fig = plt.figure(figsize=(11, 7.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[2.5, 1], hspace=0.5, wspace=0.32)
    top = fig.add_subplot(grid[0, :])
    left, right = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    story(top)
    bars(left, ci, "false_per_year", "False alerts per year (lower is better)", 1, "{:.1f}")
    bars(right, ci, "recall", "Planted problems alerted (higher is better)", 100, "{:.0f}%")
    for ax in (top, left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.text(0.125, 0.045, "Bars: 30 unseen simulated datasets, 203 planted problems. Lines: 95% "
             "intervals. All data is synthetic.", fontsize=9, color=MUTED)  # fmt: skip
    out = ROOT / "docs" / "images" / "result.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
