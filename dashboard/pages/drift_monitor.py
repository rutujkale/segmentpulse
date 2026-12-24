import plotly.graph_objects as go
import streamlit as st
from shared import (
    CFG,
    FESTIVAL,
    INK,
    METRIC,
    STATUS,
    colors,
    dates,
    festival_bands,
    load,
    names_at,
    show,
    style,
)

week = st.session_state["week"]
st.title("Drift monitor")
d = load("drift_log")
d = d[(d["week"] <= week) & d["psi"].notna()]
metric = st.selectbox(
    "Metric", [m for m in METRIC if m != "segment_size"], format_func=METRIC.get, index=2
)
d = d[d["metric"] == metric].sort_values("week")
names, ids = names_at(week), sorted(d["segment_id"].unique())
pal = colors(ids)
fig = go.Figure()
for s in ids:
    x = d[d["segment_id"] == s]
    fig.add_scatter(
        x=dates(x["week"]), y=x["psi"], mode="lines", line=dict(color=pal[s], width=2),
        name=f"{s} {names.get(s, '(retired)')}",
    )  # fmt: skip
bad = d[d["label"] == "unexpected"]
fig.add_scatter(
    x=dates(bad["week"]), y=bad["psi"], mode="markers", name="Labelled unexpected",
    marker=dict(symbol="diamond", size=10, color=INK, line=dict(color="white", width=1)),
)  # fmt: skip
limit = CFG["drift"]["psi_alert"]
fig.add_hline(y=limit, line=dict(color="#666666", dash="dash", width=1),
              annotation_text=f"Threshold {limit}", annotation_position="top left")  # fmt: skip
fig.update_layout(yaxis_title="PSI")
fig = festival_bands(style(fig, 480), int(d["week"].min()), week)
st.plotly_chart(fig, width="stretch")
st.caption(
    "PSI compares the last two weeks with the four clean weeks before them. For small segments the "
    "threshold is higher than the dashed line, because PSI is noisy when there are few orders."
)
st.subheader("Significant changes for this metric")
t = d[d["changed"]].sort_values("week", ascending=False)
st.dataframe(
    {
        "Week": t["week"], "Segment": t["segment_id"], "Label": t["label"].map(STATUS),
        "Before": [show(metric, v) for v in t["before"]],
        "After": [show(metric, v) for v in t["after"]], "PSI": t["psi"].round(2),
        "Festival": [
            ", ".join(FESTIVAL[x] for x in f.split(", ")) if isinstance(f, str) else "–"
            for f in t["festival"]
        ],
    }, hide_index=True, width="stretch",
)  # fmt: skip
st.subheader("Alert history")
a = load("decisions")
a = a[(a["week"] <= week) & (a["action"] == "alert")].sort_values("week", ascending=False)
if a.empty:
    st.write("No alerts so far.")
for r in a.to_dict("records"):
    with st.container(border=True):
        st.text(r["message"])
        st.caption(f"Slack: {r['slack_status'].replace('_', ' ')}")
