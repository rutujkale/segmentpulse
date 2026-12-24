"""python -m segmentpulse <command>. Works the same on Windows, macOS and Linux."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from .config import PROCESSED, RAW, ROOT, load_config


def load_env():
    """Read .env without overriding variables that are already set."""
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and value.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def cmd_data(args):
    from .simulate.generate import generate
    from .storage.db import Database

    cfg = load_config()
    if args.customers:
        cfg["data"]["customers"] = args.customers
    tables = generate(cfg, seed=args.seed, events=args.events)
    RAW.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "state.pkl").unlink(missing_ok=True)  # results of older data
    with Database(PROCESSED / "segmentpulse.duckdb") as db:
        db.drop_weekly()
        for name, df in tables.items():
            df.to_parquet(RAW / f"{name}.parquet", index=False)
            db.replace(name, df)
            print(f"{name}: {len(df):,} rows")


def cmd_pipeline(args):
    from .pipeline import run

    first = args.week if args.week is not None else args.first
    last = args.week if args.week is not None else args.last
    result = run(first, last)
    print(f"Ran weeks {result['first']} to {result['last']} with {result['k']} segments.")
    print(f"{len(result['alerts'])} alerts:")
    for a in result["alerts"]:
        print(f"\n{a['message']}\n  ({a['slack_status']})")


def _python(*args) -> int:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")])}
    return subprocess.call([sys.executable, *args], cwd=ROOT, env=env)


def main(argv=None):
    load_env()
    p = argparse.ArgumentParser(prog="segmentpulse", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("data", help="generate the synthetic dataset")
    d.add_argument("--customers", type=int)
    d.add_argument("--seed", type=int)
    d.add_argument("--events", choices=["demo", "random"])
    r = sub.add_parser("pipeline", help="run all weeks, or continue from the stored week")
    r.add_argument("--week", type=int, help="run one week (the next one)")
    r.add_argument("--from", dest="first", type=int)
    r.add_argument("--to", dest="last", type=int)
    sub.add_parser("evaluate", help="tune on development seeds, report on test seeds")
    sub.add_parser("dashboard", help="open the Streamlit dashboard")
    sub.add_parser("sample", help="refresh the small committed demo set in data/sample")
    sub.add_parser("test", help="run the tests")
    args = p.parse_args(argv)
    if args.command == "data":
        cmd_data(args)
    elif args.command == "pipeline":
        cmd_pipeline(args)
    elif args.command == "sample":
        from .sample import build

        build()
    elif args.command == "evaluate":
        return _python("-m", "evaluation.report")
    elif args.command == "dashboard":
        return _python("-m", "streamlit", "run", "dashboard/app.py")
    elif args.command == "test":
        return _python("-m", "pytest", "-q")
    return 0
