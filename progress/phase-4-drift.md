# Phase 4: Drift

**Status: done** (24 December 2026)

## What this phase includes

PSI, segment size and migration checks, and the logic that separates festival changes from unexpected ones.

**Done when:** precision and recall are measured on unseen seeds. This is met.

## Completed

- [x] PSI for orders, order value, COD share, discount, rating and returns, with a limit that rises for small segments
- [x] Segment size check, and migration rate as supporting information
- [x] Labels: `stable`, `seasonal`, `seasonal_unverified`, `returning`, `unexpected`
- [x] Comparison with the same festival last year, by weeks from its start and its end
- [x] One alert per problem, with a cooldown
- [x] Tuned on 12 development datasets, measured on 10 others

## Results on 10 held-out datasets (68 planted problems)

| | Precision | Recall | False alerts per year | Delay |
|---|---|---|---|---|
| SegmentPulse | 82% ± 14 | 55% ± 14 | 0.6 | 0.9 weeks |
| Without festival logic | 56% ± 14 | 71% ± 18 | 2.2 | 0.9 weeks |
| Fixed PSI 0.25, no festival logic | 46% ± 20 | 53% ± 18 | 2.6 | 0.8 weeks |

## What went wrong first

The first version reached only 51% precision and 45% recall on its test datasets, and the simple fixed threshold did better overall. On development data, most false alerts came from problems and seasons **ending**. Two rules were added: compare festivals from their end as well, and treat a return to the usual level as normal. The new version was measured on fresh datasets, not on the ones already seen. The first report is kept in `docs/evaluation/first_round`.

## Known gaps

- 16 of the 31 missed problems happened in a festival window with no earlier year to compare with.
- Changes in the small "new explorers" group are often missed.

## Next steps

Nothing is required. A useful improvement would be a better rule for the first year, for example comparing segments with each other when there is no history.
