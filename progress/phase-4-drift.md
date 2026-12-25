# Phase 4: Drift

**Status: done** (reopened and finished again on 25 December 2026)

## What this phase includes

PSI, segment size and migration checks, and the logic that separates festival changes from unexpected ones.

**Done when:** precision and recall are measured on unseen seeds. This is met.

## Completed

- [x] PSI for orders, order value, COD share, discount, rating and returns, with a limit that rises for small segments
- [x] Segment size check, and migration rate as supporting information
- [x] Labels: `stable`, `seasonal`, `seasonal_unverified`, `returning`, `unexpected`
- [x] Comparison with the same festival last year, by weeks from its start and its end
- [x] One alert per problem, with a cooldown
- [x] Once a festival is over, it excuses only a return to normal, even in the first year
- [x] A change that undoes a recent one is a recovery, not a second problem
- [x] Review list for the first festival of each kind, which cannot be judged
- [x] Compared with the obvious alternative: mute all alerts during festivals
- [x] 30 test datasets instead of 10, with 95% intervals
- [x] Tested on real orders (Online Retail II), with planted problems

## Results on 30 unseen datasets (203 planted problems)

| | Precision | Recall | False alerts per year |
|---|---|---|---|
| SegmentPulse | 64% (54 to 76) | 53% (48 to 58) | 1.3 (0.7 to 1.9) |
| Same detector, no segments | 62% (56 to 69) | 56% (50 to 62) | 1.6 (1.3 to 2.0) |
| Same detector, no calendar | 44% (39 to 50) | 62% (56 to 68) | 3.1 (2.6 to 3.8) |
| Same detector, muted during festivals | 59% (47 to 75) | 38% (33 to 44) | 1.2 (0.6 to 1.9) |
| Textbook PSI 0.25, no calendar | 39% (35 to 44) | 54% (48 to 61) | 3.4 (3.0 to 3.8) |

With the review list, 70% of problems reach a person. The list has about six entries a year, and 15% of them are real problems.

On real orders, with unchanged settings: one alert in 92 weeks, and 42 of 100 planted problems caught.

## What went wrong on the way

1. **Round 1** (50% precision, 46% recall): most false alerts came from problems and seasons ending. Two rules were added.
2. **Round 2** (80% precision, 0.6 false alerts per year) was a lucky draw from 10 datasets. On 30 others, the same detector reached 65% and 1.1.
3. **Round 3** added the rule for the weeks after a festival. It found more problems but raised more false alerts, again mostly from problems ending.
4. **Round 4** added the recovery rule. This is the reported result.

Each round used datasets the detector had never seen. All are in `docs/evaluation`.

## Known gaps

- 37 of the 95 missed problems happened in a festival with no earlier year to compare with.
- Two of the 30 datasets cause a third of all false alerts.
- On real orders, a drop in orders is hard to see (10 of 39 caught), because customers there order rarely.

## Next steps

Nothing is required. After any change to the detector, use new test seeds.
