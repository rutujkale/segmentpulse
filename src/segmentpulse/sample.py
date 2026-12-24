"""Export the dashboard's tables to data/sample, so it opens without running anything."""

from __future__ import annotations

from .config import SAMPLE
from .pipeline import DB_PATH
from .storage.db import Database

TABLES = [
    "segments", "migration", "drift_log", "decisions", "summaries", "segment_map",
    "planted_events", "k_choice",
]  # fmt: skip


def build():
    SAMPLE.mkdir(parents=True, exist_ok=True)
    with Database(DB_PATH, read_only=True) as db:
        for t in TABLES:
            df = db.read(t)
            if t == "summaries":
                df = df.drop(columns=["input"])
            df.to_parquet(SAMPLE / f"{t}.parquet", index=False)
            print(f"{t}: {len(df):,} rows")
