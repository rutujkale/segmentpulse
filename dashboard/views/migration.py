import plotly.graph_objects as go
import streamlit as st
from shared import colors, load, names_at, style, week_label

week = st.session_state["week"]
st.title("Movement between segments")
flows = load("migration")
flows = flows[flows["week"] == week]
if flows.empty:
    st.info("There is no earlier week to compare with.")
    st.stop()
st.caption(f"Changes since the previous week. {week_label(week)}")
stay = st.toggle("Include customers who stayed", value=False)
f = flows if stay else flows[flows["from_segment"] != flows["to_segment"]]
old, new = names_at(week - 1), names_at(week)
left, right = sorted(f["from_segment"].unique()), sorted(f["to_segment"].unique())
pal = colors(sorted(set(left) | set(right)))
idx_l = {s: i for i, s in enumerate(left)}
idx_r = {s: len(left) + i for i, s in enumerate(right)}


def rgba(hex_, a=0.35):
    return f"rgba({int(hex_[1:3], 16)},{int(hex_[3:5], 16)},{int(hex_[5:], 16)},{a})"


fig = go.Figure(
    go.Sankey(
        node=dict(
            label=[f"{s} {old.get(s, '')}" for s in left] + [f"{s} {new.get(s, '')}" for s in right],
            color=[pal[s] for s in left + right], pad=18, thickness=14, line_width=0,
        ),
        link=dict(
            source=f["from_segment"].map(idx_l), target=f["to_segment"].map(idx_r),
            value=f["customers"], color=[rgba(pal[s]) for s in f["from_segment"]],
        ),
        textfont=dict(color="#191919", size=13),
    )
)  # fmt: skip
st.plotly_chart(style(fig, 520, legend=False), width="stretch")
moved = flows.loc[flows["from_segment"] != flows["to_segment"], "customers"].sum()
total = flows["customers"].sum()
st.write(
    f"**{moved:,} of {total:,} customers ({moved / total:.0%}) changed segment.** Customers who "
    "were active in only one of the two weeks are not counted."
)
with st.expander("Table"):
    st.dataframe(flows.drop(columns="week"), hide_index=True)
