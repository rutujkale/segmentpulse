# Evaluation report

All data is synthetic. 10 test seeds (201 to 210), 10,000 customers and 104 weeks each, with different planted events per seed. Settings were tuned on 6 other seeds. Values are mean ± standard deviation over seeds. Text backend: `tfidf`.

## Drift alerts

| Detector | Precision | Recall | Events caught | False alerts per year | Delay (weeks) |
|---|---|---|---|---|---|
| SegmentPulse | 51% ± 20 | 45% ± 17 | 31 of 68 | 2.1 | 0.6 ± 0.8 |
| No festival logic (same tuning effort) | 36% ± 9 | 72% ± 17 | 49 of 68 | 5.3 | 0.6 ± 0.8 |
| Textbook PSI 0.25, no festival logic | 47% ± 13 | 63% ± 13 | 43 of 68 | 3.1 | 1.1 ± 1.1 |

SegmentPulse raised 72 alerts, 36 of them false. In the 79 weeks with no festival and no planted event it raised 0.03 alerts per week, against 0.08 without festival logic.

Of the 37 missed events, 19 were detected as changes but labelled `seasonal_unverified`, because they fell in a festival window with no earlier year to compare with. Those are not alerted by design.

## Seasonal or unexpected

| Labels on changes flagged as significant | Seasonal changes called seasonal | Unexpected changes called unexpected | Balanced accuracy | Plain accuracy |
|---|---|---|---|---|
| SegmentPulse | 58% | 87% | 72% | 85% |
| Always "unexpected" | 0% | 100% | 50% | 95% |

Based on 653 flagged segment-metric-weeks. A further 734 were `seasonal_unverified` and are not scored.

## Segments

| Features | ARI vs true archetype |
|---|---|
| Full vector (static + numeric + text) | 0.204 ± 0.006 |
| Without review text or rating | 0.203 ± 0.003 |
| Rating only, no text embedding | 0.111 ± 0.020 |
| Without static fields | 0.197 ± 0.003 |
| Baseline: RFM k-means, own best k | 0.076 ± 0.004 |
| Baseline: RFM k-means, same k as ours | 0.079 ± 0.004 |
| Supervised ceiling (uses the true labels) | 0.464 ± 0.005 |

ARI is 0 for random labels and 1 for a perfect match. The number of segments chosen was 4 to 6; there are six archetypes. Mean silhouette: 0.10 (ours), 0.31 (RFM). Silhouette is higher for RFM because it has three correlated columns, not because its segments are closer to the truth.

## Stability

| Setup | Customers keeping their segment, quiet weeks |
|---|---|
| Warm start + matching (ours) | 80% ± 2 |
| Cold start + matching | 78% ± 2 |
| Cold start, no matching | 19% ± 4 |

## Removing one part at a time: effect on alerts

| Detector | Precision | Recall | Events caught | False alerts per year | Delay (weeks) |
|---|---|---|---|---|---|
| Everything | 51% ± 20 | 45% ± 17 | 31 of 68 | 2.1 | 0.6 ± 0.8 |
| Without text | 50% ± 22 | 42% ± 16 | 29 of 68 | 1.9 | 0.5 ± 0.6 |
| Cold start + matching | 26% ± 11 | 42% ± 19 | 29 of 68 | 5.1 | 0.8 ± 1.1 |
| Cold start, no matching | 8% ± 5 | 38% ± 24 | 26 of 68 | 20.7 | 2.8 ± 2.3 |
| Without festival logic | 36% ± 9 | 72% ± 17 | 49 of 68 | 5.3 | 0.6 ± 0.8 |

## Summaries

- Template: 100.0% of 1,938 numbers match the source, over 480 summaries.
- Number check: when one number per summary was changed on purpose, 95.8% of 426 changes were caught.
- LLM: not measured, because no API key was available.
