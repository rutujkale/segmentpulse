# Method and design decisions

## Segments

- **Features.** Each customer is described by the last eight weeks: orders, spend, discount, COD share, returns, rating, review text, city tier and account age. Rates are shrunk for customers with few orders. Scaling and PCA are fitted once on the first weeks and then frozen, so weeks stay comparable.
- **k-means over HDBSCAN.** On three development datasets, HDBSCAN found 2 or 3 clusters, left 18% to 72% of customers unassigned and matched the true groups less well ([figures](evaluation/hdbscan_comparison.json)).
- **Stable IDs.** Each week starts from last week's centres. Clusters are then matched with last week's segments (Hungarian algorithm, on shared members and centre distance). A cluster that matches nothing gets a new ID.
- **TF-IDF over embeddings.** Neither helped the segments, and alerts were not better with the multilingual model, so the simpler method is the default. To use the other, run `pip install -e ".[text]"` and set `text_backend: sentence-transformers`. The simulated reviews are built from short phrases, so real reviews could give a different answer.

- **What segments are for.** They do not improve detection: one group of all customers does as well (F1 0.59 against 0.58). They show whom a problem affects, and they give a team stable groups to follow and act on.

## Drift

Six behaviours (orders per customer, order value, COD share, discount, rating, returns) are compared with PSI: the last two weeks against the four clean weeks before. Segment size is compared directly.

- **Measured by last week's segment.** If customers were grouped by their current segment, k-means would hide the problem, because affected customers move to another segment.
- **Noise limit.** With no real change, PSI / (1/n + 1/m) is roughly chi-squared. The threshold is never below twice its 99th percentile, so small segments do not raise false alarms.
- **Weeks inside an open problem are kept out of the baseline.** Otherwise the problem becomes the new normal and its end looks like a second problem.

Each significant change then gets one label:

| Label | Rule | What happens |
|---|---|---|
| `seasonal` | In a festival, or up to six weeks after one, and no more than 2.5 times the same festival's change last year | Logged |
| `returning` | Ends closer to the usual level than it started, or undoes a change of the last eight weeks | Logged |
| `seasonal_unverified` | The same, but with no earlier year to compare with | Review list |
| `unexpected` | Everything else | Alert |

- **Festivals are matched by weeks from the festival, not by week number,** from both the start and the end of the window. Dates move, and weddings and the IPL differ in length from year to year.
- **A festival that is over excuses only a return to normal.** In the weeks after it, a move away from the usual level is an alert, even in the first year.
- **One problem, one alert.** The same change in several segments is grouped, and a cooldown stops repeats.

The festival dates were looked up, with sources in [`configs/festivals.yaml`](../configs/festivals.yaml). The simulated period runs from 1 July 2024 to 28 June 2026, so Navratri, Diwali, the wedding season, Holi and the IPL each occur twice after the pipeline starts.

## Summaries

The language model receives totals for a segment, never customers or review text. Its answer must fit a fixed structure, and every number in it must appear in the source. One retry is allowed, then a template takes over. Only the latest week uses the model. Any provider with an OpenAI-style API works: set `LLM_API_KEY`, and `LLM_BASE_URL` for a provider other than the one in `configs/config.yaml`.

## Evaluation

- **No leaks.** The loader drops the true groups before the pipeline starts, and tests confirm that deleting future data changes nothing.
- **An alert is correct** if it names the right metric and direction between the start of a planted problem and three weeks after its end.
- **Tuning and testing use different datasets.** Whenever the detector changed after a test, the next test used datasets it had never seen. All rounds are reported.
- **Intervals** resample whole datasets, and compare detectors on the same ones.
- **Real orders.** [`evaluation/real_drift.py`](../evaluation/real_drift.py) plants problems in Online Retail II and uses the settings tuned on simulated data. The dataset has no reviews, discounts or payment modes, so only orders per customer, order value and segment size are tested.

## Project layout

| Folder | Contents |
|---|---|
| `configs/` | Settings, festival dates, planted events |
| `src/segmentpulse/` | Simulator, features, segmentation, drift, summaries, alerts, storage |
| `evaluation/` | Scoring, baselines, tuning, real-data tests, README figure |
| `dashboard/` | Streamlit app |
| `progress/` | What each phase covers, what is done and what is open |
| `tests/` | Includes no-future-data tests and an end-to-end Slack test against a local server |
