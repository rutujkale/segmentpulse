"""The project in one screen: what it does, how well, and one example to click on."""

import json

import plotly.graph_objects as go
import streamlit as st
from shared import (
    CFG,
    INK,
    METRIC,
    ROOT,
    dates,
    festival_bands,
    load,
    style,
    week_start,
)

# The metric in which each planted problem shows first.
SHOWS_IN = {
    "orders_down": "orders_per_customer", "basket_down": "order_value", "complaints_up": "rating",
    "cod_share_up": "cod_share", "discount_up": "discount_pct",
}  # fmt: skip
OURS, PLAIN = "SegmentPulse", "Same detector, no calendar"

log, dec = load("drift_log"), load("decisions")
events = load("planted_events")
changes = log[log["changed"] & (log["label"] != "stable")]
alerts, reviews = dec[dec["action"] == "alert"], dec[dec["action"] == "review"]

st.title("Which changes in customer behaviour deserve an alert?")
st.write(
    "In Indian e-commerce, Diwali, the wedding season and the IPL move every metric. A monitor that "
    "reacts to all of them is soon ignored. SegmentPulse groups customers into segments every week, "
    "compares each change with **the same festival a year earlier**, and alerts only on the rest."
)

path = ROOT / "docs" / "evaluation" / "results.json"
if path.exists():
    r = json.loads(path.read_text(encoding="utf-8"))["drift"]
    ours, plain = r[OURS], r[PLAIN]
    cut = 1 - ours["false_per_year"] / plain["false_per_year"]
    a, b, c = st.columns(3)
    a.metric(
        "False alerts per year",
        f"{ours['false_per_year']:.1f}",
        f"{-cut:.0%} against {plain['false_per_year']:.1f} without the calendar",
        delta_color="inverse",
    )
    b.metric("Planted problems alerted", f"{ours['caught'] / ours['events']:.0%}",
             f"{plain['caught'] / plain['events']:.0%} without the calendar", delta_color="off",
             delta_arrow="off")  # fmt: skip
    c.metric("Alerted or on the review list", f"{ours['surfaced_recall']:.0%}",
             f"{ours['reviews_per_year']:.0f} list entries a year", delta_color="off",
             delta_arrow="off")  # fmt: skip
    st.caption(
        f"Measured on 30 unseen simulated datasets with {ours['events']} planted problems. The "
        "calendar costs some recall. The segments do not find more problems, but they show which "
        "customers are affected. Both are explained on the Evaluation page."
    )

st.subheader("Two years of one simulated shop")
st.markdown(
    f"**{len(changes)}** weekly segment changes were statistically significant. "
    f"They became **{len(alerts)}** alerts and **{len(reviews)}** entries on a review list."
)
planted = events[events["kind"] == "unexpected"]
shown = {*changes["metric"], *planted["change"].map(SHOWS_IN)}
rows = [m for m in reversed(METRIC) if m in shown]
fig = go.Figure()
for i, e in enumerate(planted.itertuples()):
    fig.add_shape(
        type="rect", x0=week_start(CFG, e.start_week), x1=week_start(CFG, e.end_week + 1),
        y0=rows.index(SHOWS_IN[e.change]) - 0.38, y1=rows.index(SHOWS_IN[e.change]) + 0.38,
        line=dict(color=INK, width=1.5), name="Planted problem", showlegend=i == 0,
    )  # fmt: skip


def points(df, name, marker, text):
    fig.add_scatter(
        x=dates(df["week"]), y=[rows.index(m) for m in df["metric"]], mode="markers", name=name,
        marker=marker, text=text, hovertemplate="%{text}<extra></extra>",
    )  # fmt: skip


quiet = changes[changes["label"].isin(["seasonal", "returning"])]
quiet = quiet.drop_duplicates(["week", "metric"])
points(
    quiet, "Explained: no alert", dict(size=9, color="#b5b5b5"),
    [f"Week {x.week}: {METRIC[x.metric]}<br>Matches last year or returns to normal"
     for x in quiet.itertuples()],
)  # fmt: skip
points(
    reviews, "No earlier year: review list",
    dict(size=11, color="#f2a600", symbol="square", line=dict(color="white", width=1)),
    [f"Week {x.week}: {METRIC[x.metric]} {x.direction}<br>First festival of its kind, so not judged"
     for x in reviews.itertuples()],
)  # fmt: skip
points(
    alerts, "Alert", dict(size=15, color="#d03b3b", symbol="diamond", line=dict(color="white", width=1)),
    [f"Week {x.week}: {METRIC[x.metric]} {x.direction}<br>Alert sent" for x in alerts.itertuples()],
)  # fmt: skip
first, last = int(log["week"].min()), int(log["week"].max())
fig = festival_bands(style(fig, 460), first, last)
fig.update_yaxes(
    tickvals=list(range(len(rows))),
    ticktext=[METRIC[m] for m in rows],
    range=[-0.6, len(rows) - 0.4],
)
fig.update_xaxes(range=[week_start(CFG, first - 1), week_start(CFG, last + 2)])
st.plotly_chart(fig, width="stretch")
st.caption(
    "Grey bands are festivals. In the first year there is nothing to compare them with, so changes go "
    "to the review list. A year later the same changes are recognised. Boxes mark the planted problems, "
    "which the detector never sees, in the metric they affect most. An open problem alerts once, so its "
    "later weeks are not drawn."
)

if len(alerts):
    worst = alerts.sort_values("psi", ascending=False).iloc[0]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("What the team receives")
        with st.container(border=True):
            st.text(worst["message"])
    with right:
        st.subheader("Look further")

        def open_week(week=int(worst["week"])):
            st.session_state["week"] = week

        st.button(
            f"Set the dashboard to week {int(worst['week'])}", on_click=open_week, type="primary"
        )
        st.page_link("views/overview.py", label="Overview: segments and open alerts that week")
        st.page_link(
            "views/drift_monitor.py", label="Drift monitor: the evidence behind each alert"
        )
        st.page_link(
            "views/evaluation.py", label="Evaluation: how it was tested, and where it fails"
        )
