# Evaluation report

All data is synthetic. 10 test seeds (301 to 310), 10,000 customers and 104 weeks each, with different planted events per seed. Settings were tuned on 12 other seeds. Values are mean ± standard deviation over seeds. Text backend: `tfidf`.

## Drift alerts

| Detector | Precision | Recall | Events caught | False alerts per year | F1 (pooled) | Delay (weeks) |
|---|---|---|---|---|---|---|
| SegmentPulse | 82% ± 14 | 55% ± 14 | 37 of 68 | 0.6 | 0.65 | 0.9 ± 1.0 |
| No festival logic (same tuning effort) | 56% ± 14 | 71% ± 18 | 48 of 68 | 2.2 | 0.62 | 0.9 ± 1.1 |
| Textbook PSI 0.25, no festival logic | 46% ± 20 | 53% ± 18 | 36 of 68 | 2.6 | 0.48 | 0.8 ± 0.8 |

SegmentPulse raised 49 alerts, 10 of them false. In the 57 weeks with no festival and no planted event it raised 0.00 alerts per week, against 0.02 without festival logic.

Of the 31 missed events, 16 were detected as changes but labelled `seasonal_unverified`, because they fell in a festival window with no earlier year to compare with. Those are not alerted by design.

Year 2 only, when last year's festivals are available to compare with (pooled over seeds):

| Detector | Precision | Recall | Events |
|---|---|---|---|
| SegmentPulse | 84% | 71% | 48 |
| No festival logic (same tuning effort) | 64% | 73% | 48 |
| Textbook PSI 0.25, no festival logic | 47% | 58% | 48 |

## Seasonal or unexpected

| Labels on changes flagged as significant | Seasonal changes not called unexpected | Unexpected changes called unexpected | Balanced accuracy | Plain accuracy |
|---|---|---|---|---|
| SegmentPulse | 97% | 86% | 91% | 90% |
| Always "unexpected" | 0% | 100% | 50% | 58% |

Based on 404 seasonal and 550 unexpected segment-metric-weeks. A further 782 were `seasonal_unverified` and are not scored.

## Segments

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

| Detector | Precision | Recall | Events caught | False alerts per year | F1 (pooled) | Delay (weeks) |
|---|---|---|---|---|---|---|
| Everything | 82% ± 14 | 55% ± 14 | 37 of 68 | 0.6 | 0.65 | 0.9 ± 1.0 |
| Multilingual embeddings | 71% ± 30 | 52% ± 21 | 35 of 68 | 1.1 | 0.57 | 0.9 ± 1.0 |
| Without text | 79% ± 12 | 55% ± 14 | 37 of 68 | 0.7 | 0.64 | 0.9 ± 1.0 |
| Cold start + matching | 52% ± 11 | 56% ± 15 | 38 of 68 | 2.3 | 0.53 | 0.9 ± 1.0 |
| Cold start, no matching | 12% ± 5 | 55% ± 19 | 37 of 68 | 20.7 | 0.20 | 2.5 ± 2.3 |
| Without festival logic | 56% ± 14 | 71% ± 18 | 48 of 68 | 2.2 | 0.62 | 0.9 ± 1.1 |

## Summaries

- Template: 100.0% of 1,950 numbers match the source, over 480 summaries.
- Number check: when one number per summary was changed on purpose, 95.8% of 424 changes were caught.
- LLM: not measured, because no API key was available.

## Real orders: Online Retail II

36,975 real orders from 2009-12-01 to 2011-12-09, followed over 94 weeks with 5 segments. The dataset has no true groups, so this shows only that segments can be followed on real behaviour, not that they are correct.

| Setup | Customers keeping their segment |
|---|---|
| Warm start + matching (ours) | 86% |
| Cold start + matching | 81% |
| Cold start, no matching | 22% |
