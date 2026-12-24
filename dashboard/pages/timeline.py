import plotly.graph_objects as go
import streamlit as st
from shared import colors, dates, festival_bands, load, names_at, style

week = st.session_state["week"]
st.title("Segments over time")
MEASURES = {
    "Customers": "customers", "COD share": "cod_share", "Average order value (Rs)": "avg_order_value",
    "Average discount (%)": "discount_pct", "Orders in 8 weeks": "order_count",
    "Average rating": "avg_rating",
}  # fmt: skip
label = st.selectbox("Show", list(MEASURES))
col = MEASURES[label]
seg = load("segments")
seg = seg[seg["week"] <= week]
names, ids = names_at(week), sorted(seg["segment_id"].unique())
pal = colors(ids)
fig = go.Figure()
for s in ids:
    d = seg[seg["segment_id"] == s].sort_values("week")
    fig.add_scatter(
        x=dates(d["week"]), y=d[col], mode="lines", name=f"{s} {names.get(s, '(retired)')}",
        line=dict(color=pal[s], width=2),
    )  # fmt: skip
if col == "cod_share":
    fig.update_yaxes(tickformat=".0%")
fig.update_layout(hovermode="x unified", yaxis_title=label)
fig = festival_bands(style(fig, 520), int(seg["week"].min()), week)
st.plotly_chart(fig, width="stretch")
st.caption(
    "Grey bands are festival windows, including the shopping weeks before them. Values cover a "
    "rolling eight weeks, so a festival shows up during its window and fades afterwards."
)
with st.expander("Table"):
    st.dataframe(seg.pivot(index="week", columns="segment_id", values=col).round(2))
