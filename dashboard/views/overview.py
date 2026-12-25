import plotly.graph_objects as go
import streamlit as st
from shared import STATUS, colors, load, style, week_label

week = st.session_state["week"]
seg = load("segments")
now = seg[seg["week"] == week].sort_values("customers", ascending=False)
before = seg[seg["week"] == week - 1]
dec = load("decisions")
opened = dec[(dec["week"] == week) & (dec["action"].isin(["alert", "suppress"]))]

st.title("Customer segments this week")
st.caption(week_label(week))
a, b, c = st.columns(3)
total, prev = int(now["customers"].sum()), int(before["customers"].sum())
a.metric("Active customers", f"{total:,}", f"{total - prev:+,} vs last week" if prev else None)
b.metric("Segments", len(now))
c.metric("Open alerts", len(opened))
to_review = dec[(dec["week"] == week) & (dec["action"] == "review")]
if len(to_review):
    st.info(
        f"{len(to_review)} change(s) this week went to the review list, because this is the first "
        "festival of its kind in the data. See the Drift monitor."
    )
for r in opened.to_dict("records"):
    source = dec[
        (dec["metric"] == r["metric"]) & (dec["direction"] == r["direction"])
        & (dec["action"] == "alert") & (dec["week"] <= week)
    ].iloc[-1]  # fmt: skip
    st.warning(source["message"].replace("\n", "  \n").replace("$", r"\$"))

left, right = st.columns([3, 2])
with left:
    st.subheader("Segments")
    summ = load("summaries")
    summ = summ[summ["week"] == week].set_index("segment_id")
    for r in now.to_dict("records"):
        with st.container(border=True):
            st.markdown(f"**{r['name']}** · {r['segment_id']} · {STATUS[r['drift_label']]}")
            st.write(summ.loc[r["segment_id"], "summary"])
with right:
    st.subheader("Segment map")
    label = dict(zip(now["segment_id"], now["name"], strict=True))
    pick = st.selectbox(
        "Highlight", list(label), format_func=lambda s: f"{s} {label[s]}", key="map_segment"
    )
    pts = load("segment_map")
    pts = pts[pts["week"] == week]
    rest, own = pts[pts["segment_id"] != pick], pts[pts["segment_id"] == pick]
    fig = go.Figure()
    fig.add_scatter(
        x=rest["x"], y=rest["y"], mode="markers", name="Other segments",
        marker=dict(size=7, color="#d0d0d0"), text=rest["segment_id"].map(label),
        hovertemplate="%{text}<extra></extra>",
    )  # fmt: skip
    fig.add_scatter(
        x=own["x"], y=own["y"], mode="markers", name=label[pick],
        marker=dict(size=9, color=colors([pick])[pick], line=dict(color="white", width=1)),
        hovertemplate=label[pick] + "<extra></extra>",
    )  # fmt: skip
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    st.plotly_chart(style(fig, 460), width="stretch")
    st.caption(
        "A sample of 400 customers. Customers who behave alike sit close together. The two "
        "directions are combinations of all features, so they have no units."
    )
