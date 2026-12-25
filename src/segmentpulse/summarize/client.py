"""Get a checked summary: cache -> model -> one retry -> template."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import requests

from .prompt import SCHEMA, SYSTEM, template, user_message
from .validate import validate


def llm_call(model: str, base_url: str):
    """Return ask(messages) -> text, or None when LLM_API_KEY is not set.

    Works with any provider that offers an OpenAI-style chat completions endpoint.
    """
    key = os.environ.get("LLM_API_KEY")
    if not key:
        return None
    url = f"{(os.environ.get('LLM_BASE_URL') or base_url).rstrip('/')}/chat/completions"

    def ask(messages):
        reply = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": [{"role": "system", "content": SYSTEM}, *messages],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "segment_summary", "strict": True, "schema": SCHEMA},
                },
            },
            timeout=60,
        )
        if reply.status_code != 200:
            raise RuntimeError(f"HTTP {reply.status_code}")
        choice = reply.json()["choices"][0]
        if choice.get("finish_reason") != "stop" or not choice["message"].get("content"):
            raise RuntimeError(f"no usable answer: {choice.get('finish_reason')}")
        return choice["message"]["content"]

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
