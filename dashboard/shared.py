"""Data loading and chart helpers shared by all pages."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from segmentpulse.calendar import festival_windows  # noqa: E402
from segmentpulse.config import (  # noqa: E402
    PROCESSED,
    SAMPLE,
    load_config,
    load_festivals,
    week_start,
)
from segmentpulse.summarize.prompt import LABELS, show  # noqa: E402

CFG = load_config()
WINDOWS = festival_windows(CFG, load_festivals())
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e8e8e8", "rgba(120,120,120,0.10)"
STATUS = {
    "stable": "✓ Stable",
    "returning": "↩ Back to usual",
    "seasonal": "◷ Seasonal",
    "seasonal_unverified": "? Seasonal, unverified",
    "unexpected": "⚠ Unexpected",
}
FESTIVAL = {
    "raksha_bandhan": "Raksha Bandhan", "navratri_dussehra": "Navratri", "diwali": "Diwali",
    "wedding_season": "Weddings", "holi": "Holi", "ipl": "IPL",
}  # fmt: skip
METRIC = {k: v[0].upper() + v[1:] for k, v in LABELS.items()}
__all__ = ["METRIC", "show"]


@st.cache_data(show_spinner="Loading results...")
def _load(name: str, source: str, stamp: float) -> pd.DataFrame:
    if source == "database":
        with duckdb.connect(str(PROCESSED / "segmentpulse.duckdb"), read_only=True) as con:
            return con.execute(f'SELECT * FROM "{name}"').df()
    return pd.read_parquet(SAMPLE / f"{name}.parquet")


@st.cache_data
def _source(stamp: float) -> str:
    if stamp:
        try:
            with duckdb.connect(str(PROCESSED / "segmentpulse.duckdb"), read_only=True) as con:
                q = "SELECT count(*) FROM information_schema.tables WHERE table_name = 'segments'"
                if con.execute(q).fetchone()[0]:
                    return "database"
        except duckdb.Error:
            pass  # for example, locked by a running pipeline
    return "sample"


def source() -> str:
    db = PROCESSED / "segmentpulse.duckdb"
    return _source(db.stat().st_mtime if db.exists() else 0.0)


def load(name: str) -> pd.DataFrame:
    db = PROCESSED / "segmentpulse.duckdb"
    return _load(name, source(), db.stat().st_mtime if db.exists() else 0.0)


def week_label(week: int) -> str:
    return f"Week {week} · from {week_start(CFG, week):%d %b %Y}"


def pick_week() -> int:
    weeks = sorted(load("segments")["week"].unique())
    st.session_state.setdefault("week", int(weeks[-1]))
    st.session_state["week"] = st.session_state["week"]  # keep the choice across pages
    return st.sidebar.select_slider("Week", options=weeks, key="week", format_func="Week {}".format)


def colors(ids) -> dict[str, str]:
    """A segment keeps its colour everywhere. Past eight segments, use grey."""
    every = sorted(load("segments")["segment_id"].unique())
    all_ = {s: PALETTE[i] if i < len(PALETTE) else "#9c9c9c" for i, s in enumerate(every)}
    return {s: all_[s] for s in ids}


def names_at(week: int) -> dict[str, str]:
    df = load("segments")
    df = df[df["week"] == week]
    return dict(zip(df["segment_id"], df["name"], strict=True))


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=INK, size=13),
        showlegend=legend,
        legend=dict(orientation="h", y=-0.18, x=0),
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, showgrid=False, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED)
    return fig


def festival_bands(fig: go.Figure, first: int, last: int) -> go.Figure:
    """Shade festival windows. Neighbouring labels alternate height so they do not collide."""
    shown = [w for w in WINDOWS if w.last_week >= first and w.first_week <= last]
    for i, w in enumerate(shown):
        x0, x1 = week_start(CFG, w.first_week), week_start(CFG, w.last_week + 1)
        fig.add_vrect(x0=x0, x1=x1, fillcolor=BAND, line_width=0, layer="below")
        fig.add_annotation(
            x=x0 + (x1 - x0) / 2, y=1.0 + 0.055 * (i % 3), yref="paper", yanchor="bottom",
            text=FESTIVAL[w.festival], showarrow=False, font=dict(size=11, color=MUTED),
        )  # fmt: skip
    fig.update_layout(margin_t=70)
    return fig


def dates(weeks) -> list:
    return [week_start(CFG, w) for w in weeks]
