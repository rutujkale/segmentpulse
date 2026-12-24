"""Format an alert and post it to a Slack incoming webhook."""

from __future__ import annotations

import requests

from ..summarize.prompt import CHECKS, LABELS, show


def format_alert(decision: dict, names: dict, themes: dict | None = None) -> str:
    r = decision["main"]
    seg, metric = r["segment_id"], r["metric"]
    psi = "" if r["psi"] is None else f" (PSI {r['psi']:.2f})"
    lines = [
        f"[UNEXPECTED SHIFT] {seg} {names.get(seg, '')} | Week {decision['week']}",
        f"{LABELS[metric][0].upper() + LABELS[metric][1:]}: "
        f"{show(metric, r['before'])} -> {show(metric, r['after'])}{psi}",
    ]
    if r["festival"]:
        past = r["last_year_change"] or 0.0
        lines.append(
            f"Festival window active ({r['festival'].replace('_', ' ').title().replace('Ipl', 'IPL')}), but the change is "
            f"{100 * r['relative_change']:+.0f}% against {100 * past:+.0f}% last year."
        )
    else:
        lines.append("No festival window active.")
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
