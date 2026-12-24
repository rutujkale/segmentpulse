import pandas as pd
import streamlit as st
from shared import ROOT, load

st.title("Evaluation")
st.write(
    "The data is simulated, so the right answers are known. The pipeline never sees them. "
    "They are used only on this page and in the evaluation report."
)
st.subheader("Planted events in this dataset")
ev, dec = load("planted_events"), load("decisions")
alerts = dec[dec["action"] == "alert"]
rows = []
for e in ev[ev["kind"] == "unexpected"].itertuples():
    hit = alerts[(alerts["week"] >= e.start_week) & (alerts["week"] <= e.end_week + 3)]
    rows.append(
        {
            "Event": e.change.replace("_", " "), "Group": e.affected_group.replace("_", " "),
            "Weeks": f"{e.start_week}–{e.end_week}", "Strength": e.strength,
            "Alerts in that period": "; ".join(
                f"week {r.week}: {r.metric.replace('_', ' ')} {r.direction}" for r in hit.itertuples()
            ) or "none",
        }
    )  # fmt: skip
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("One dataset is an example, not a result. The scores below use ten held-out datasets.")
report = ROOT / "docs" / "evaluation" / "report.md"
if report.exists():
    st.markdown(report.read_text(encoding="utf-8").replace("# Evaluation report", "", 1))
else:
    st.info("Run the evaluation step to create the report (make evaluate).")
