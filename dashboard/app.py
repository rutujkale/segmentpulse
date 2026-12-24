"""SegmentPulse dashboard. Run with: python -m segmentpulse dashboard"""

import streamlit as st
from shared import CFG, pick_week, source

st.set_page_config(page_title="SegmentPulse", page_icon="📊", layout="wide")
page = st.navigation(
    [
        st.Page("pages/overview.py", title="Overview", default=True),
        st.Page("pages/segment_detail.py", title="Segment detail"),
        st.Page("pages/timeline.py", title="Timeline"),
        st.Page("pages/migration.py", title="Migration"),
        st.Page("pages/drift_monitor.py", title="Drift monitor"),
        st.Page("pages/evaluation.py", title="Evaluation"),
    ]
)
pick_week()
st.sidebar.caption(
    f"All customers, orders and reviews are synthetic ({CFG['data']['customers']:,} customers). "
    + ("Showing your own pipeline run." if source() == "database" else "Showing the demo set.")
)
page.run()
