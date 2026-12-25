"""SegmentPulse dashboard. Run with: python -m segmentpulse dashboard"""

import streamlit as st
from shared import CFG, pick_week, source

st.set_page_config(page_title="SegmentPulse", page_icon="📊", layout="wide")
# The folder is not called "pages": Streamlit would then load a page on its own, without this
# file, when a link to it is the first thing opened after a start.
page = st.navigation(
    [
        st.Page("views/start.py", title="Start here", default=True),
        st.Page("views/overview.py", title="Overview"),
        st.Page("views/segment_detail.py", title="Segment detail"),
        st.Page("views/timeline.py", title="Timeline"),
        st.Page("views/migration.py", title="Migration"),
        st.Page("views/drift_monitor.py", title="Drift monitor"),
        st.Page("views/evaluation.py", title="Evaluation"),
    ]
)
pick_week()
st.sidebar.caption(
    f"All customers, orders and reviews are synthetic ({CFG['data']['customers']:,} customers). "
    + ("Showing your own pipeline run." if source() == "database" else "Showing the demo set.")
)
page.run()
