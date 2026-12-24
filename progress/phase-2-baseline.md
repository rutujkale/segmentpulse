# Phase 2: Baseline

**Status: done** (24 December 2026)

## What this phase includes

Weekly customer snapshots, RFM features (recency, frequency, monetary value) and plain k-means to compare against.

**Done when:** baseline scores are saved and the no-future-data test passes. Both are met.

## Completed

- [x] Snapshot of every customer with an order in the last 8 weeks
- [x] Eight numeric features, four static features, rating and review flag
- [x] Test: a snapshot is identical when all later data is deleted
- [x] Test: segments and weekly counts are also identical when later data is deleted
- [x] Test: snapshot values match a calculation done by hand
- [x] RFM k-means baseline, scored on 10 held-out datasets

## Results

| Segments | ARI (0 is random, 1 is perfect) |
|---|---|
| RFM k-means, best number of segments | 0.077 ± 0.006 |
| RFM k-means, same number of segments as ours | 0.081 ± 0.004 |

## Decisions

- **Active customer** means at least one order in the last 8 weeks. Quiet customers are not segmented.
- **COD, discount and return rates are pulled towards the average** for customers with few orders. One COD order should not make someone a "100% COD" customer.

## Next steps

Nothing is needed here.
