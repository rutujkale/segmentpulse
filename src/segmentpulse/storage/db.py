"""DuckDB storage. Weekly tables are replaced week by week, so reruns are safe."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

RAW_TABLES = ["customers", "orders", "reviews", "planted_events"]
WEEKLY_TABLES = [
    "segments", "assignments", "migration", "drift_log", "decisions", "summaries", "segment_map",
]  # fmt: skip


class Database:
    def __init__(self, path: Path, read_only: bool = False):
        path = Path(path)
        if not read_only:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path), read_only=read_only)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.con.close()

    def tables(self) -> set[str]:
        return {
            r[0]
            for r in self.con.execute("SELECT table_name FROM information_schema.tables").fetchall()
        }  # noqa: E501

    def replace(self, name: str, df: pd.DataFrame):
        self.con.register("incoming", df)
        self.con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM incoming')
        self.con.unregister("incoming")

    def write_weeks(self, name: str, df: pd.DataFrame, first: int, last: int):
        """Replace rows for weeks first..last."""
        if name in self.tables():
            self.con.execute(f'DELETE FROM "{name}" WHERE week BETWEEN ? AND ?', [first, last])
            if len(df):
                self.con.register("incoming", df)
                self.con.execute(f'INSERT INTO "{name}" BY NAME SELECT * FROM incoming')
                self.con.unregister("incoming")
        elif len(df):
            self.replace(name, df)

    def drop_weekly(self):
        for t in WEEKLY_TABLES:
            self.con.execute(f'DROP TABLE IF EXISTS "{t}"')

    def read(self, name: str) -> pd.DataFrame:
        return self.con.execute(f'SELECT * FROM "{name}"').df()
