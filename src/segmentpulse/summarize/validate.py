"""Check the shape of a summary and every number in it."""

from __future__ import annotations

import re

from .prompt import SCHEMA

NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
WORDS = ("eight weeks", "8 weeks", "8-week", "Tier 1", "Tier 2", "Tier 3", "tier 1", "tier 2",
         "tier 3")  # fmt: skip


def schema_errors(out) -> list[str]:
    if not isinstance(out, dict):
        return ["not a JSON object"]
    errors = [f"missing field: {k}" for k in SCHEMA["required"] if k not in out]
    errors += [f"unknown field: {k}" for k in out if k not in SCHEMA["properties"]]
    for k in ("segment_id", "name", "summary", "suggested_action"):
        if k in out and (not isinstance(out[k], str) or not out[k].strip()):
            errors.append(f"{k} must be non-empty text")
    changes = out.get("key_changes", [])
    if not isinstance(changes, list):
        return [*errors, "key_changes must be a list"]
    for c in changes:
        ok = isinstance(c, dict) and set(c) == {"metric", "from", "to"}
        ok = ok and isinstance(c["metric"], str)
        ok = ok and all(
            isinstance(c[k], (int, float)) and not isinstance(c[k], bool) for k in ("from", "to")
        )
        if not ok:
            errors.append("bad key_changes entry")
    return errors


def _numbers(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k not in ("segment_id", "name", "week"):
                yield from _numbers(v)
    elif isinstance(node, list):
        for v in node:
            yield from _numbers(v)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield float(node)


def text_numbers(text: str) -> list[tuple[float, int, bool]]:
    """(value, decimals, is a percentage) for each number in free text."""
    for w in WORDS:
        text = text.replace(w, " ")
    out = []
    for m in NUMBER.finditer(text):
        raw = m.group().rstrip(",").replace(",", "")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        out.append((float(raw), decimals, text[m.end() : m.end() + 1] == "%"))
    return out


def number_report(out: dict, source: dict) -> tuple[int, int, list[str]]:
    """Return (numbers checked, numbers that match the source, problems)."""
    known = list(_numbers(source))
    checked = matched = 0
    problems = []
    text = f"{out['summary']} {out['suggested_action']}"
    for value, decimals, percent in text_numbers(text.replace(source["segment_id"], " ")):
        # A number may be rounded, but not further than the digits it shows.
        tol = 0.5 * 10**-decimals + 1e-9
        options = known + ([100 * v for v in known] if percent else [])
        if source.get("week") is not None:
            options = [*options, float(source["week"])]
        checked += 1
        if any(abs(abs(value) - abs(v)) <= tol for v in options):
            matched += 1
        else:
            problems.append(f"{value:g} is not in the source data")
    rows = {c["metric"]: c for c in source["changes_vs_trailing_baseline"]}
    for c in out["key_changes"]:
        for end in ("from", "to"):
            checked += 1
            if c["metric"] in rows and abs(c[end] - rows[c["metric"]][end]) <= 0.005 + 1e-9:
                matched += 1
            else:
                problems.append(f"{c['metric']} {end}={c[end]} is not in the source data")
    return checked, matched, problems


def validate(out, source: dict) -> list[str]:
    errors = schema_errors(out)
    if errors:
        return errors
    if out["segment_id"] != source["segment_id"]:
        errors.append("wrong segment_id")
    return errors + number_report(out, source)[2]
