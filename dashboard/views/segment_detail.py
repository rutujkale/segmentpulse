import json

import pandas as pd
import streamlit as st
from shared import METRIC, STATUS, load, names_at, show, week_label

week = st.session_state["week"]
names = names_at(week)
st.title("Segment detail")
st.caption(week_label(week))
sid = st.selectbox("Segment", sorted(names), format_func=lambda s: f"{s} {names[s]}")

seg = load("segments")
row = seg[(seg["week"] == week) & (seg["segment_id"] == sid)].iloc[0]
past = seg[(seg["week"] == week - 4) & (seg["segment_id"] == sid)]
everyone = seg[seg["week"] == week]
summ = load("summaries")
s = summ[(summ["week"] == week) & (summ["segment_id"] == sid)].iloc[0]

with st.container(border=True):
    st.markdown(f"**{s['name']}** · {STATUS[row['drift_label']]}")
    st.write(s["summary"])
    st.write(f"**Next step:** {s['suggested_action']}")
    st.caption("Written by a language model" if s["source"].startswith("llm") else "Template text")

METRICS = [
    ("customers", "Customers", "{:,.0f}"),
    ("order_count", "Orders in 8 weeks", "{:.1f}"),
    ("avg_order_value", "Average order (Rs)", "{:,.0f}"),
    ("discount_pct", "Average discount (%)", "{:.0f}"),
    ("cod_share", "COD share", "{:.0%}"),
    ("return_rate", "Return rate", "{:.0%}"),
    ("avg_rating", "Average rating", "{:.1f}"),
    ("migration_rate", "Left since last week", "{:.0%}"),
]
w = everyone["customers"] / everyone["customers"].sum()
rows = []
for key, label, fmt in METRICS:
    rows.append(
        {
            "Metric": label,
            "This week": fmt.format(row[key]) if pd.notna(row[key]) else "–",
            "4 weeks ago": fmt.format(past.iloc[0][key])
            if len(past) and pd.notna(past.iloc[0][key])
            else "–",
            "All segments": fmt.format(everyone["customers"].sum())
            if key == "customers"
            else fmt.format((everyone[key] * w).sum())
            if everyone[key].notna().all()
            else "–",
        }
    )
left, right = st.columns([3, 2])
left.subheader("Key metrics")
left.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
right.subheader("Complaint themes")
themes = json.loads(row["themes"])
if themes:
    right.dataframe(
        pd.DataFrame({"Theme": themes.keys(), "Reviews this week": themes.values()}),
        hide_index=True, width="stretch",
    )  # fmt: skip
    right.caption("Keyword matches in reviews rated 3 or lower.")
else:
    right.write("No complaints matched a theme this week.")

changes = json.loads(s["key_changes"])
if changes:
    st.subheader("Significant changes")
    st.dataframe(
        pd.DataFrame(
            [{"Metric": METRIC[c["metric"]], "Before": show(c["metric"], c["from"]),
              "Now": show(c["metric"], c["to"])} for c in changes]
        ), hide_index=True,
    )  # fmt: skip
