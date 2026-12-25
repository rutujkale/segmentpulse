"""Format an alert and post it to a Slack incoming webhook."""

from __future__ import annotations

import requests

from ..summarize.prompt import CHECKS, LABELS, festival_name, show, split_festivals


def _festival_line(r: dict) -> str:
    """Say which festivals are running, which have ended, and what happened last year."""
    if not r["festival"]:
        return "No festival is running or has just ended."
    running, ended = split_festivals(r["festival"], r["festival_running"])
    parts = []
    if running:
        parts.append(f"Festival running: {', '.join(map(festival_name, running))}.")
    if ended:
        parts.append(f"Festival ended recently: {', '.join(map(festival_name, ended))}.")
    change, past = f"{100 * r['relative_change']:+.0f}%", r["last_year_change"]
    if past is None:
        parts.append(f"The change is {change}. There is no earlier year to compare with.")
    elif abs(past) < 0.005:
        parts.append(f"The change is {change}, with no similar change at that time last year.")
    else:
        parts.append(f"The change is {change}, against {100 * past:+.0f}% at that time last year.")
    return " ".join(parts)


def format_alert(decision: dict, names: dict, themes: dict | None = None) -> str:
    r = decision["main"]
    seg, metric = r["segment_id"], r["metric"]
    psi = "" if r["psi"] is None else f" (PSI {r['psi']:.2f})"
    lines = [
        f"[UNEXPECTED SHIFT] {seg} {names.get(seg, '')} | Week {decision['week']}",
        f"{LABELS[metric][0].upper() + LABELS[metric][1:]}: "
        f"{show(metric, r['before'])} -> {show(metric, r['after'])}{psi}",
    ]
    lines.append(_festival_line(r))
    others = [s for s in decision["segments"] if s != seg]
    if others:
        lines.append("Also seen in: " + ", ".join(f"{s} {names.get(s, '')}" for s in others))
    if metric in ("rating", "returns") and themes:
        top = ", ".join(f"{k} ({v})" for k, v in list(themes.items())[:3])
        lines.append(f"Complaint themes this week: {top}")
    lines.append(f"Suggested check: {CHECKS[(metric, decision['direction'])]}")
    return "\n".join(lines)


def send(text: str, webhook_url: str | None, timeout: float = 10) -> str:
    """Return 'sent', 'not_configured' or 'failed: ...'. Never raises."""
    if not webhook_url:
        return "not_configured"
    try:
        r = requests.post(webhook_url, json={"text": text}, timeout=timeout)
    except requests.RequestException as e:
        # The message could contain the webhook URL, which is a secret.
        return f"failed: {type(e).__name__}"
    return "sent" if r.status_code == 200 else f"failed: HTTP {r.status_code}"
