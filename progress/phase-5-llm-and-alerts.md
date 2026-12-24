# Phase 5: LLM and alerts

**Status: mostly done** (24 December 2026). It has not been tried with a real API key or a real Slack channel.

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
- [x] End-to-end test: the planted courier failure sends exactly one rating alert
- [x] In the demo dataset, all five planted problems raise one alert each, with no false alerts. This is one example, not a measured result.

## Results

- Template summaries: all 1,950 numbers match the source.
- Number check: 96% of numbers changed on purpose were caught.
- Language model summaries: **not measured**, because there was no API key.

## Next steps

1. Copy `.env.example` to `.env` and add `ANTHROPIC_API_KEY`. Run `pip install -e ".[llm]"`, `make pipeline` and `make evaluate`. The report then includes the language model's score.
2. Create a Slack incoming webhook and add `SLACK_WEBHOOK_URL`. Only the latest week is posted. The demo has no alert in its last week, so test with `python -m segmentpulse pipeline --to 72`.
