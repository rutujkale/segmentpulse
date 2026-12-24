"""Paths, config loading and the week <-> date convention.

Week ``t`` covers the seven days starting at ``start_date + 7 * t``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(os.environ.get("SEGMENTPULSE_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SAMPLE = ROOT / "data" / "sample"


def _read(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def load_config() -> dict:
    return _read("config.yaml")


def load_festivals() -> dict:
    return _read("festivals.yaml")["festivals"]


def load_events() -> dict:
    return _read("events.yaml")


def week_start(cfg: dict, week: int) -> pd.Timestamp:
    return pd.Timestamp(cfg["start_date"]) + pd.Timedelta(days=7 * int(week))


def week_cutoff(cfg: dict, week: int) -> pd.Timestamp:
    """Last day that a snapshot for ``week`` may use."""
    return week_start(cfg, week) + pd.Timedelta(days=6)


def to_week(cfg: dict, date) -> int:
    return (pd.Timestamp(date) - pd.Timestamp(cfg["start_date"])).days // 7
