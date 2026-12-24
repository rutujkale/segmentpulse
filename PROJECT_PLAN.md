# SegmentPulse: Live Customer Segmentation Engine

> Working name. Segments customers every week, explains each segment in plain English, and alerts the team when a segment shifts for a reason the festival calendar does not explain.

## 1. Overview

**Problem.** Most customer segmentation is done once and put in a slide deck. In Indian e-commerce, Diwali, IPL and wedding season change what people buy, how they pay and how often they order. Old segments go stale, and marketing targets the wrong people.

**Solution.** A weekly pipeline that:

1. combines profile, order and review data for each customer
2. groups customers into segments
3. tracks the same segment from week to week
4. separates expected festival changes from unexpected ones
5. writes a short summary of each segment
6. sends a Slack alert when something needs attention

**User.** A growth or CRM manager at a D2C brand.

**Questions it must answer**

- Who are our customer groups this week?
- Which groups grew, shrank or changed behaviour?
- Is that change seasonal or unusual?
- What evidence supports that?

### In scope

- Simulated Indian D2C data with known, planted shifts
- Weekly batch pipeline, dashboard, Slack alerts, evaluation report

### Out of scope for version 1

- Real-time streaming, user login, automatic marketing campaigns, cloud scaling

## 2. Architecture

```mermaid
flowchart TD
    A[Data simulator] --> B[(DuckDB)]
    B --> C[Weekly customer snapshot]
    C --> D1[Static features]
    C --> D2[Numeric features]
    C --> D3[Text embeddings]
    D1 --> E[Combined customer vector]
    D2 --> E
    D3 --> E
    E --> F[Weekly clustering]
    F --> G[Match with last week's segments]
    G --> H[Drift checks]
    I[Festival calendar] --> H
    H --> J{Change type}
    J -->|Stable or seasonal| K[Log]
    J -->|Unexpected| L[Slack alert]
    G --> M[LLM summary]
    H --> M
    M --> N[Dashboard]
    K --> N
    M --> L
```

## 3. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Standard for data and ML work |
| Storage | DuckDB + Parquet | SQL support, no server to run |
| Processing | pandas | Enough for this data size |
| Text embeddings | sentence-transformers, multilingual model | Handles English and Hinglish reviews |
| Clustering | scikit-learn k-means; HDBSCAN as a comparison | Simple default, tested against an alternative |
| Segment matching | SciPy `linear_sum_assignment` | Hungarian algorithm |
| Drift | PSI and size/migration checks, own code | Easy to explain in interviews |
| Summaries | Any LLM API, plus a template fallback | The pipeline still works without an API key |
| Alerts | Slack incoming webhook | One HTTP request |
| Dashboard | Streamlit + Plotly | Fast to build and deploy |
| Quality | pytest, ruff, GitHub Actions | Shows engineering discipline |

## 4. Data design

### Why simulate?

- Public datasets rarely have Indian festivals, COD, city tiers and reviews together.
- Planting the shifts means the right answer is known, so detection can be **measured**.

State clearly in the README that the data is synthetic.

**Real-data check:** run the clustering part on a public dataset as well.

- *Olist* has orders and reviews, but most customers buy only once, so it is weak for week-to-week tracking.
- *Online Retail II (UCI)* has repeat purchases, but no reviews.

### Size

- 10,000 customers, 104 weeks (two years, so year 1 festivals give a baseline for year 2)
- Start with 1,000 customers while developing

### Tables

**customers**

| Column | Type | Example |
|---|---|---|
| customer_id | string | C00042 |
| signup_date | date | 2025-01-14 |
| city_tier | int | 2 |
| age_band | string | 25-34 |
| acquisition_channel | string | instagram |
| true_archetype | string | evaluation only, never a feature |

**orders**

| Column | Type | Example |
|---|---|---|
| order_id | string | O000918 |
| customer_id | string | C00042 |
| order_date | date | 2025-10-12 |
| category | string | personal_care |
| amount | float | 749.0 |
| discount_pct | float | 20.0 |
| payment_mode | string | cod / upi / card |
| returned | bool | false |

**reviews**

| Column | Type | Example |
|---|---|---|
| review_id | string | R00311 |
| order_id | string | O000918 |
| customer_id | string | C00042 |
| review_date | date | 2025-10-18 |
| rating | int | 4 |
| text | string | "Delivery late thi but product accha hai" |

**planted_events** (evaluation only)

| Column | Type | Example |
|---|---|---|
| event_id | string | E03 |
| start_week, end_week | int | 71, 75 |
| affected_group | string | tier2_value_seekers |
| change | string | cod_share_up |
| strength | float | 0.25 |
| kind | string | seasonal / unexpected |

### Customer archetypes

1. **Tier 2 value seekers:** discount-led, high COD
2. **Metro loyalists:** frequent, prepaid, low discount
3. **Festive-only shoppers:** quiet, then large festival orders
4. **Wedding-season buyers:** high-value baskets in a short period
5. **At-risk customers:** falling frequency, more complaints
6. **New explorers:** recent signup, low spend, many categories

Give the archetypes overlap and noise. If they are perfectly separated, the clustering result means nothing.

### Planted events

| Kind | Examples |
|---|---|
| Seasonal | Diwali spend rise, IPL-time COD rise, wedding basket size rise |
| Unexpected | Courier failure raises complaints, competitor launch cuts loyalist orders, COD jump outside any festival |

## 5. Pipeline design

### 5.1 Weekly snapshot

Each week, compute every active customer's features over a **rolling 8-week window**. Use only data up to that week, never future data.

| Block | Features |
|---|---|
| Static | city tier, age band, channel, account age |
| Numeric | recency, order count, total spend, average order value, discount share, COD share, return rate, category count |
| Text | mean embedding of recent reviews, average rating, `has_review` flag |

### 5.2 Combined vector

1. Log-transform skewed values such as spend, then scale.
2. One-hot encode the static fields.
3. Reduce text embeddings with PCA to about 20-30 dimensions.
4. Balance the blocks with weights so that text does not dominate because it has more columns.
5. Fit scalers and PCA on a reference period and **freeze them**. Refitting weekly would make weeks incomparable.
6. For customers with no reviews, use the average text vector and `has_review = 0`.

### 5.3 Clustering

- Default: k-means, with k chosen from 4-10 using silhouette score, stability and readability.
- Start each week from last week's centroids to reduce random changes.
- Compare with HDBSCAN once, then record which was chosen and why.

### 5.4 Segment matching

Cluster numbers are arbitrary: this week's cluster 3 can be last week's cluster 1.

1. Build a similarity table between old and new clusters, using shared customers (Jaccard) and centroid distance.
2. Find the best one-to-one match with the Hungarian algorithm.
3. Below a minimum similarity, treat it as a **new** segment and mark the old one **retired**.
4. Keep a permanent `segment_id` such as `SEG-004`.

### 5.5 Drift detection

| Check | Catches |
|---|---|
| Segment size change | Growth or shrinkage |
| Migration rate | Customers moving between segments |
| PSI per feature | Behaviour changing inside a segment |
| Review theme or rating change | Rising complaints |

**PSI:** `sum((actual% - expected%) * ln(actual% / expected%))` across bins.

Common starting guide: below 0.10 is stable, 0.10-0.25 is moderate, above 0.25 is large. Tune this on development data. Small segments give noisy PSI, so set a minimum size (for example, 100 customers) and avoid empty bins.

**Seasonal or unexpected?**

1. Compare with the trailing baseline. No significant change → `stable`.
2. If changed, is a festival window active?
3. If yes, compare with the change seen in the same festival last year. Similar size and direction → `seasonal`.
4. Otherwise → `unexpected`.
5. Alert only on `unexpected`, with a cooldown so the same issue is not sent every week.

Festival dates move each year, so match by **weeks relative to the festival**, not by week number. In year 1 there is no history, so label those changes `seasonal_unverified`.

### 5.6 LLM summary

**Input:** aggregated segment statistics, changes from last week, drift label, and a few review themes. No names or customer IDs.

**Output (JSON):**

```json
{
  "segment_id": "SEG-004",
  "name": "Tier 2 value seekers",
  "summary": "Two short sentences.",
  "key_changes": [{"metric": "cod_share", "from": 0.41, "to": 0.58}],
  "suggested_action": "One sentence."
}
```

**Guardrails**

- Validate the JSON schema.
- Check every number against the input statistics.
- On failure, retry once, then use a template summary.
- Describe changes, not causes, unless the data supports the cause.
- Cache results so that reruns do not cost money.

### 5.7 Drift agent

The agent coordinates the steps: read drift results → fetch evidence → write the explanation → decide whether to alert → log the decision.

Keep **detection in statistical code** and use the LLM only for investigation and wording. That is cheaper, testable and easier to defend.

**Example alert**

```text
[UNEXPECTED SHIFT] SEG-004 Tier 2 value seekers | Week 73
COD share: 41% -> 58% (PSI 0.31)
No festival window active.
Suggested check: prepaid payment failures or a recent checkout change.
```

## 6. Dashboard

| Page | Shows |
|---|---|
| Overview | Active customers, segments, open alerts, segment map |
| Segment detail | Summary, key metrics, sample review themes |
| Timeline | Size over time with festival bands |
| Migration | Sankey chart of movement between segments |
| Drift monitor | PSI by segment, threshold line, alert history |
| Evaluation | Scores against the planted events |

## 7. Repository structure

```text
segmentpulse/
├── README.md
├── PROJECT_PLAN.md
├── pyproject.toml
├── Makefile
├── .env.example
├── .gitignore
├── configs/
│   ├── config.yaml          # windows, weights, thresholds
│   ├── festivals.yaml       # festival dates by year
│   └── events.yaml          # planted shifts
├── data/                    # git-ignored
│   ├── raw/
│   ├── processed/
│   └── sample/              # small demo set, committed
├── src/segmentpulse/
│   ├── simulate/
│   │   ├── customers.py
│   │   ├── orders.py
│   │   ├── reviews.py
│   │   └── events.py
│   ├── features/
│   │   ├── snapshot.py
│   │   ├── text.py
│   │   └── combine.py
│   ├── segment/
│   │   ├── cluster.py
│   │   └── match.py
│   ├── drift/
│   │   ├── metrics.py
│   │   ├── seasonality.py
│   │   └── agent.py
│   ├── summarize/
│   │   ├── prompt.py
│   │   ├── client.py
│   │   └── validate.py
│   ├── alerts/slack.py
│   ├── storage/db.py
│   └── pipeline.py          # runs one week or a range
├── evaluation/
│   ├── baseline.py
│   ├── clustering_eval.py
│   ├── drift_eval.py
│   └── summary_eval.py
├── dashboard/
│   ├── app.py
│   └── pages/
├── notebooks/01_exploration.ipynb
├── tests/
│   ├── test_snapshot.py     # includes no-future-data test
│   ├── test_match.py
│   ├── test_drift.py
│   └── test_validate.py
└── .github/workflows/ci.yml
```

### Starter config

Starting values to tune, not final ones.

```yaml
seed: 42
data:
  customers: 10000
  weeks: 104
snapshot:
  window_weeks: 8
features:
  text_pca_dims: 24
  weights: {static: 0.5, numeric: 1.0, text: 0.7}
clustering:
  method: kmeans
  k_range: [4, 10]
matching:
  min_similarity: 0.3
drift:
  baseline_weeks: 4
  psi_alert: 0.25
  size_change_alert: 0.20
  min_segment_size: 100
  cooldown_weeks: 2
```

### Commands to support

```bash
make data        # generate the dataset
make pipeline    # run all weeks
make evaluate    # create the metrics report
make dashboard   # launch Streamlit
make test
```

## 8. Evaluation

This section separates the project from a tutorial copy.

| Area | Metric | Compare against |
|---|---|---|
| Clustering | Adjusted Rand Index vs `true_archetype`, silhouette | k-means on RFM only |
| Stability | Customers keeping their segment in no-event weeks | Without matching and warm start |
| Drift | Precision, recall, detection delay in weeks | Fixed threshold, no festival logic |
| False alarms | Alerts per quiet week | Same baseline |
| Seasonality | Correct seasonal vs unexpected labels | Always "unexpected" |
| Summaries | Share of numbers that match the source data | Template summary |

**Rules for honest results**

- Tune thresholds on some random seeds and report on **different seeds** with different planted events.
- Report the average and spread over several seeds, not the best run.
- Remove one part at a time (text, matching, festival logic) to show what each adds.
- If text does not help, report that. It is a useful finding.

## 9. Build plan

A suggested part-time order. Adjust the pace, but keep the sequence.

| Phase | Build | Done when |
|---|---|---|
| **1. Data** (week 1) | Repo setup, simulator, planted events, DuckDB | Charts show festival peaks; the same seed gives the same data |
| **2. Baseline** (week 2) | Weekly snapshots, RFM features, plain k-means | Baseline scores saved; no-future-data test passes |
| **3. Segmentation** (week 3) | Text embeddings, combined vector, weekly clustering, matching | Segment IDs persist across weeks |
| **4. Drift** (week 4) | PSI, size, migration, festival logic | Precision and recall measured on unseen seeds |
| **5. LLM and alerts** (week 5) | Summaries, validation, agent, Slack | An unexpected planted event sends one correct alert |
| **6. Ship** (week 6) | Dashboard, tests, README, deployment, demo video | A stranger can run it from the README |

### Minimum version if time is short

Simulator + numeric features + k-means + matching + PSI with festival logic + one Streamlit page. Add text, LLM and Slack afterwards.

## 10. Risks

| Risk | Response |
|---|---|
| Synthetic data makes the task too easy | Add noise and overlap; test clustering on a public dataset |
| Text embeddings dominate | Block weights and an ablation test |
| Clusters jump every week | Warm start, frozen scaling, matching |
| Too many alerts | Minimum segment size, cooldown, tuned thresholds |
| LLM invents numbers | Number check and template fallback |
| API cost | Summarise segments, not customers; cache results |
| Too much scope | Finish the minimum version first |

## 11. README checklist

- [ ] One-line pitch and dashboard GIF
- [ ] Live demo link
- [ ] Architecture diagram
- [ ] Results table with the baseline
- [ ] Clear note that the data is synthetic
- [ ] Setup in five commands or fewer
- [ ] Design decisions and limitations

## 12. Resume and interview

**Resume bullets** (replace X, Y, Z and N with measured results only)

- Built a weekly customer segmentation pipeline combining profile, order and review data for N simulated customers.
- Designed festival-aware drift detection that caught X% of planted shifts at Y% precision, against Z% precision for a fixed-threshold baseline.
- Added validated LLM segment summaries and Slack alerts, served through a Streamlit dashboard.

**Questions to prepare**

1. Why simulated data, and what are its limits?
2. How do you know that this week's segment is the same as last week's?
3. How do you separate Diwali from a real change?
4. Why PSI, and when does it fail?
5. Why not let the LLM detect drift?
6. Did text embeddings improve the result? By how much?
7. What would change with one million customers?

## 13. First tasks

- [ ] Create the repo and folder structure
- [ ] Fill in `festivals.yaml` with verified dates for both simulated years
- [ ] Write `simulate/customers.py` with the six archetypes
- [ ] Write `simulate/orders.py` with festival effects
- [ ] Plot weekly orders and COD share to confirm the patterns look realistic
