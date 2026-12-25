# Phase 3: Segmentation

**Status: done** (24 December 2026)

## What this phase includes

Text features, the combined customer vector, weekly clustering, and matching so that a segment keeps its ID.

**Done when:** segment IDs persist across weeks. This is met.

## Completed

- [x] Combined vector with a weight per block. Scaling and PCA are fitted once, then frozen.
- [x] Number of segments chosen from 4 to 10 by silhouette, stability and minimum size
- [x] Weekly k-means that starts from last week's centres
- [x] Hungarian matching with permanent IDs, and new and retired segments
- [x] HDBSCAN compared once. k-means was kept.
- [x] TF-IDF text features, which work offline
- [x] Multilingual embedding model compared with TF-IDF. TF-IDF was kept.
- [x] Real-data check on Online Retail II

## Results on 10 held-out datasets

| | Result |
|---|---|
| ARI, full vector | 0.204 ± 0.005 |
| ARI, multilingual embeddings instead of TF-IDF | 0.205 ± 0.005 |
| ARI, without text | 0.204 ± 0.005 |
| ARI, RFM baseline | 0.077 ± 0.006 |
| Customers who keep their segment in quiet weeks | 81% ± 1 |
| The same without matching and warm start | 20% ± 9 |

**Text did not help,** with either method. Alerts were not better with the multilingual model either (F1 0.67 against 0.71 on the same datasets), though the settings were tuned for TF-IDF. Rating alone, without the other text columns, made it worse (0.123), because two columns then carry the whole text weight.

## What the segments add to the alerts

They do not help to find problems: with everyone in one group, F1 is 0.59 against 0.58. They do show whom a problem affects. The segments named in an alert hold 31% of customers but 59% of the affected ones.

## Result on real orders

Online Retail II has 36,975 real orders over two years. With 5 segments followed over 94 weeks, 86% of customers keep their segment from week to week, against 22% without matching and warm start. The dataset has no reviews and no true groups, so this does not show that the segments are correct.

## Next steps

Nothing is required. To repeat the checks:

1. **Text model:** run `pip install -e ".[text]"`, then `make evaluate`. The multilingual row appears in the report.
2. **Real data:** download Online Retail II into `data/external/` and run `python -m evaluation.public_data`.
