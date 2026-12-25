# Phase 5: LLM and alerts

**Status: mostly done** (25 December 2026). It has not been tried with a real API key or a real Slack channel.

## What this phase includes

Segment summaries, checks on every number, the drift agent and Slack alerts.

**Done when:** an unexpected planted event sends one correct alert. This is met against a local stand-in for Slack.

## Completed

- [x] Prompt that contains totals only: no names, IDs or review text
- [x] Check of the answer's structure and of every number in it
- [x] One retry, then a template summary
- [x] Stored answers, so reruns cost nothing
- [x] Agent that groups changes, applies the cooldown and logs each decision with a reason
- [x] Slack message with evidence, complaint themes and a suggested check
- [x] Alerts say which festivals are running and which have already ended
- [x] End-to-end test: the planted courier failure sends exactly one rating alert
- [x] Works with any provider that has an OpenAI-style API, set to `gpt-4o`. Tested against a local stand-in: a good answer, an invented number, and a failing provider.
- [x] In the demo dataset, five alerts: four name the planted problem, and one names a side effect of the fifth (order value fell when the best customers stopped ordering). This is one example, not a measured result.

## Results

- Template summaries: all 1,934 numbers match the source.
- Number check: 96% of numbers changed on purpose were caught.
- Language model summaries: **not measured**, because there was no API key.

## Next steps

1. Copy `.env.example` to `.env` and add `LLM_API_KEY`. Then run the `data`, `pipeline` and `evaluate` commands from the README. The report then includes the language model's score.
2. Create a Slack incoming webhook and add `SLACK_WEBHOOK_URL`. Only the latest week is posted. The demo has no alert in its last week, so test with `python -m segmentpulse pipeline --to 72`.
