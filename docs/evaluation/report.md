# Evaluation report

All data is synthetic, except in the last two sections. Alerts are scored on 30 unseen datasets (seeds 501 to 530), 10,000 customers and 104 weeks each, with different planted problems in each. Settings were tuned on 12 other datasets, with the same grid search for every tuned detector. Brackets are 95% bootstrap intervals over datasets. Text backend: `tfidf`.

## Drift alerts

| Detector | Precision | Recall | Events caught | False alerts per year | F1 | Delay (weeks) |
|---|---|---|---|---|---|---|
| SegmentPulse | 64% (54 to 76) | 53% (48 to 58) | 108 of 203 | 1.3 (0.7 to 1.9) | 0.58 (0.52 to 0.65) | 0.8 ± 0.9 |
| Same detector, no calendar | 44% (39 to 50) | 62% (56 to 68) | 126 of 203 | 3.1 (2.6 to 3.8) | 0.52 (0.46 to 0.57) | 0.8 ± 0.7 |
| Same detector, muted during festivals | 59% (47 to 75) | 38% (33 to 44) | 78 of 203 | 1.2 (0.6 to 1.9) | 0.47 (0.40 to 0.54) | 1.2 ± 1.2 |
| Textbook PSI 0.25, no calendar | 39% (35 to 44) | 54% (48 to 61) | 110 of 203 | 3.4 (3.0 to 3.8) | 0.45 (0.41 to 0.50) | 1.2 ± 1.3 |

The same comparison as differences, on the same datasets. An interval that does not include 0 is a difference that chance alone is unlikely to explain.

| SegmentPulse against | Precision | Recall | False alerts per year | F1 |
|---|---|---|---|---|
| Same detector, no calendar | +20 points (+13 to +28) | -9 points (-13 to -4) | -1.8 (-2.2 to -1.5) | +0.06 (+0.02 to +0.11) |
| Same detector, muted during festivals | +5 points (-3 to +11) | +15 points (+9 to +21) | +0.1 (-0.2 to +0.4) | +0.11 (+0.06 to +0.17) |
| Textbook PSI 0.25, no calendar | +25 points (+15 to +36) | -1 points (-7 to +5) | -2.1 (-2.6 to -1.6) | +0.13 (+0.07 to +0.19) |

SegmentPulse raised 186 alerts, 67 of them false. Two of the 30 datasets account for 22 of those. In the 247 weeks with no festival and no planted event it raised 0.06 alerts per week, against 0.04 without the calendar.

### Review list

Changes in a festival with no earlier year to compare with are not alerted. They go on a review list: 5.8 entries per year, of which 15% are real problems. Counting that list, 142 of 203 problems (70%) reach a person, against 108 (53%) through alerts alone.

### All rounds

The detector was changed after each earlier round, so each round used datasets it had never seen. Round 2 looked much better than it was: with only 10 datasets it was a lucky draw. The same detector on the 30 datasets of round 3 reached 65% precision, 48% recall and 1.1 false alerts per year. That is why there are now 30 datasets and intervals.

| Round | Test seeds | What was new | Precision | Recall | False alerts per year | F1 |
|---|---|---|---|---|---|---|
| 1 | 201 to 210 | first version | 50% | 46% | 2.1 | 0.48 |
| 2 | 301 to 310 | match festivals from their end, ignore returns to normal | 80% | 54% | 0.6 | 0.65 |
| 3 | 401 to 430 | judge the weeks after a festival, add the review list | 59% | 55% | 1.6 | 0.57 |
| **4 (result)** | 501 to 530 | treat a change that undoes another as a recovery | 64% | 53% | 1.3 | 0.58 |

### Year 2

Year 2 only, when last year's festivals are available to compare with (pooled over seeds):

| Detector | Precision | Recall | Events |
|---|---|---|---|
| SegmentPulse | 67% | 63% | 143 |
| Same detector, no calendar | 50% | 60% | 143 |
| Same detector, muted during festivals | 62% | 40% | 143 |
| Textbook PSI 0.25, no calendar | 42% | 52% | 143 |

### Seasonal or unexpected

| Labels on changes flagged as significant | Seasonal changes not called unexpected | Unexpected changes called unexpected | Balanced accuracy | Plain accuracy |
|---|---|---|---|---|
| SegmentPulse | 85% | 77% | 81% | 80% |
| Always "unexpected" | 0% | 100% | 50% | 56% |

Based on 1163 seasonal and 1453 unexpected segment-metric-weeks. A further 1791 were `seasonal_unverified` and are not scored.

## Segments

Measured on seeds 301 to 310, mean ± standard deviation. The segmentation has not changed since those were first used.

| Features | ARI vs true archetype |
|---|---|
| Full vector (static + numeric + text) | 0.204 ± 0.005 |
| Full vector, multilingual embeddings instead of TF-IDF | 0.205 ± 0.005 |
| Without review text or rating | 0.204 ± 0.005 |
| Rating only, no text embedding | 0.123 ± 0.017 |
| Without static fields | 0.197 ± 0.005 |
| Baseline: RFM k-means, own best k | 0.077 ± 0.006 |
| Baseline: RFM k-means, same k as ours | 0.081 ± 0.004 |
| Supervised ceiling (uses the true labels) | 0.444 ± 0.007 |

ARI is 0 for random labels and 1 for a perfect match. The number of segments chosen was 5 to 5; there are six archetypes. Mean silhouette: 0.11 (ours), 0.31 (RFM). Silhouette is higher for RFM because it has three correlated columns, not because its segments are closer to the truth.

## Stability

| Setup | Customers keeping their segment, quiet weeks |
|---|---|
| Warm start + matching (ours) | 81% ± 1 |
| Cold start + matching | 79% ± 4 |
| Cold start, no matching | 20% ± 9 |

## Removing one part at a time: effect on alerts

On seeds 301 to 310, which an earlier version was scored on. Compare the rows with each other, not with the result above.

| Detector | Precision | Recall | Events caught | False alerts per year | F1 | Delay (weeks) |
|---|---|---|---|---|---|---|
| Everything | 77% (68 to 87) | 66% (59 to 74) | 45 of 68 | 0.9 (0.5 to 1.3) | 0.71 (0.65 to 0.77) | 1.0 ± 1.2 |
| Multilingual embeddings | 69% (53 to 85) | 65% (54 to 74) | 44 of 68 | 1.3 (0.5 to 2.2) | 0.67 (0.54 to 0.77) | 1.2 ± 1.4 |
| Without text | 74% (66 to 82) | 66% (59 to 74) | 45 of 68 | 1.0 (0.6 to 1.4) | 0.70 (0.63 to 0.76) | 1.0 ± 1.2 |
| Cold start + matching | 55% (45 to 64) | 68% (59 to 76) | 46 of 68 | 2.4 (1.8 to 3.2) | 0.61 (0.52 to 0.69) | 1.0 ± 1.1 |
| Cold start, no matching | 12% (10 to 14) | 54% (43 to 66) | 37 of 68 | 22.5 (21.3 to 23.6) | 0.20 (0.16 to 0.23) | 2.1 ± 2.0 |
| Without the calendar | 56% (49 to 64) | 71% (59 to 80) | 48 of 68 | 2.1 (1.6 to 2.6) | 0.63 (0.53 to 0.70) | 0.9 ± 1.1 |

## Summaries

- Template: 100.0% of 1,934 numbers match the source, over 480 summaries.
- Number check: when one number per summary was changed on purpose, 95.8% of 426 changes were caught.
- LLM: not measured, because no API key was available.

## What the segments add to the alerts

**They do not help to find problems.** With every customer in one group, and settings tuned the same way, the detector does about as well:

| Detector | Precision | Recall | Events caught | False alerts per year | F1 | Delay (weeks) |
|---|---|---|---|---|---|---|
| Same detector, no segments | 62% (56 to 69) | 56% (50 to 62) | 114.0 of 203.0 | 1.6 (1.3 to 2.0) | 0.59 (0.54 to 0.65) | 1.0 ± 1.1 |

SegmentPulse against it: F1 -0.01 (-0.09 to +0.07), false alerts per year -0.3 (-1.0 to +0.5). Both intervals include 0.

**They show whom a problem affects.** 70 correct alerts were about a problem that hit one customer type. The segments named in those alerts held 31% of all customers but 59% of the affected type. That type made up 66% of the named segments, against 33% of all customers, and was over-represented in 66 of the 70 alerts. It barely works for the small `new_explorers` type.

## Real orders: Online Retail II

36,975 real orders from 2009-12-01 to 2011-12-09, followed over 94 weeks with 5 segments. The dataset has no true groups, so this shows only that segments can be followed on real behaviour, not that they are correct.

| Setup | Customers keeping their segment |
|---|---|
| Warm start + matching (ours) | 86% |
| Cold start + matching | 81% |
| Cold start, no matching | 22% |

## Alerts on real orders

The same real orders, 92 weeks, with the settings tuned on simulated data and October to New Year marked as the season. Nobody labelled this history, so the first column is a count, not a score. For the other columns, 100 runs each plant one problem in the real orders (30% to 60% fewer orders, or baskets 30% to 60% smaller, for four to six weeks). It counts as caught only if the untouched orders do not raise the same alert. The calendar changes little here: there is only one season with an earlier year to compare with, and it raises few alerts either way.

| Detector | Alerts on the untouched orders | Planted problems alerted | Alerted or on the review list |
|---|---|---|---|
| SegmentPulse | 1 (0 in season) | 42 of 100 | 47 of 100 |
| No calendar | 2 (1 in season) | 45 of 100 | 45 of 100 |
| Mute in season | 1 (0 in season) | 41 of 100 | 41 of 100 |
