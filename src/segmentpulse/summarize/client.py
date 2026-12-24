"""Get a checked summary: cache -> model -> one retry -> template."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .prompt import SCHEMA, SYSTEM, template, user_message
from .validate import validate


def anthropic_call(model: str):
    """Return ask(messages) -> text, or None when there is no key or no SDK."""
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    client = anthropic.Anthropic()

    def ask(messages):
        reply = client.messages.create(
            model=model,
            max_tokens=4000,
            system=SYSTEM,
            messages=messages,
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": SCHEMA},
            },
        )
        if reply.stop_reason != "end_turn":
            raise RuntimeError(f"no usable answer: {reply.stop_reason}")
        return "".join(b.text for b in reply.content if b.type == "text")

    return ask


class Summariser:
    def __init__(self, model: str, cache_dir: Path, ask=None):
        self.model, self.cache_dir, self.ask = model, Path(cache_dir), ask

    def _path(self, data) -> Path:
        key = json.dumps([self.model, SYSTEM, SCHEMA, data], sort_keys=True, ensure_ascii=False)
        return self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"

    def __call__(self, data: dict, use_model: bool = True) -> dict:
        """Return the summary plus ``source`` (llm, llm_cached or template) and ``problems``."""
        if self.ask is None or not use_model:
            return {**template(data), "source": "template", "problems": []}
        path = self._path(data)
        if path.exists():
            return {
                **json.loads(path.read_text(encoding="utf-8")),
                "source": "llm_cached",
                "problems": [],
            }
        messages = [{"role": "user", "content": user_message(data)}]
        problems: list[str] = []
        for _ in range(2):
            text = ""
            try:
                text = self.ask(messages)
                out = json.loads(text)
                found = validate(out, data)
            except Exception as e:  # an API or JSON failure must never stop the pipeline
                out, found = None, [f"{type(e).__name__}: {e}"]
            if not found:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                return {**out, "source": "llm", "problems": problems}
            problems += found
            # Start again with the problems listed, rather than continuing the bad answer.
            note = "\n\nAn earlier answer was rejected: " + "; ".join(found)
            messages = [{"role": "user", "content": user_message(data) + note}]
        return {**template(data), "source": "template_after_failure", "problems": problems}
