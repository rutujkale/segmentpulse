# SegmentPulse

**Segments customers every week, follows each segment over time, and alerts the team only when a change is not explained by the festival calendar.**

> **All data in this project is synthetic.** Customers, orders, reviews and problems are simulated for an imaginary Indian D2C brand. The results show how well the method recovers known, planted changes. They do not show how it would perform on a real business.

![Dashboard tour](docs/images/dashboard.gif)

## Why

In Indian e-commerce, Diwali, the IPL and the wedding season change what people buy and how they pay. A simple drift monitor raises an alarm at every festival, and people stop reading it. SegmentPulse compares each change with the same festival a year earlier and alerts only on the rest.

## Results

Measured on 10 held-out simulated datasets (seeds 301 to 310), each with 10,000 customers, 104 weeks and its own planted problems. Settings were tuned on 12 other datasets. Values are mean ± standard deviation over datasets.

| Alerts | Precision | Recall | False alerts per year |
|---|---|---|---|
| **SegmentPulse** | **82% ± 14** | 55% ± 14 | **0.6** |
| Same detector without festival logic, tuned the same way | 56% ± 14 | 71% ± 18 | 2.2 |
| Fixed threshold (PSI 0.25), no festival logic | 46% ± 20 | 53% ± 18 | 2.6 |

| Segments | ARI against the true groups |
|---|---|
| **SegmentPulse** | **0.204 ± 0.005** |
| RFM k-means | 0.077 ± 0.006 |
| Supervised model that is given the true groups (rough ceiling) | 0.444 ± 0.007 |

What these numbers say, including the unflattering parts:

- **Festival logic trades recall for precision.** It cuts false alerts from 2.2 to 0.6 per year but misses more problems. 16 of the 31 misses fell in a festival window with no earlier year to compare with. In year 2, once last year's festivals are known, recall is 71% against 73% without the logic, at 84% precision against 64%.
- **Overall F1 is only slightly better:** 0.65 against 0.62. The gain is in fewer false alerts, not in finding more problems.
- **Review text did not improve the segments.** ARI is 0.204 without text, 0.204 with TF-IDF and 0.205 with a multilingual embedding model. Alerts were not better with the multilingual model either (71% ± 30 precision, 52% ± 21 recall, with settings tuned for TF-IDF), so the simpler TF-IDF is the default.
- **Matching is what makes weekly tracking possible.** In quiet weeks, 81% of customers keep their segment. Without matching and warm starts, it is 20%.
- **Tracking also holds on real orders.** On [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (36,975 orders, 94 weeks), 86% of customers keep their segment from week to week, against 22% without matching and warm starts. That dataset has no true groups, so it says nothing about whether the segments are correct.
- **The groups overlap a lot, on purpose.** An ARI of 0.20 means that segments are useful descriptions of behaviour, not a recovery of the simulator's groups.

This is the second evaluation round. The first (seeds 201 to 210) gave 51% precision and 45% recall. I then changed two rules using development data only, and measured again on fresh datasets. Both rounds are in [`docs/evaluation`](docs/evaluation/report.md).

## Run it

Needs Python 3.11 or newer.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
.\make dashboard
```

**macOS or Linux**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make dashboard
```

The dashboard opens on a small stored demo set. To rebuild everything yourself:

| Command | What it does | Time on 4 cores |
|---|---|---|
| `make data` | Generates the synthetic dataset | seconds |
| `make pipeline` | Runs all weeks and stores the results | 1 to 2 minutes |
| `make evaluate` | Scores the held-out datasets | 10 to 20 minutes the first time |
| `make dashboard` | Opens the dashboard | seconds |
| `make test` | Runs the tests | 1 to 2 minutes |

On Windows, `make.bat` stands in for make: type `.\make` in PowerShell or `make` in Command Prompt. If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. On any system, `python -m segmentpulse <command>` does the same.

To run one week at a time, as a weekly job would: `python -m segmentpulse pipeline --to 70`, then `python -m segmentpulse pipeline --week 71`.

**Optional.** Copy `.env.example` to `.env` and add:

- `ANTHROPIC_API_KEY` (and `pip install -e ".[llm]"`) to have the latest week's summaries written by a language model. Without it, summaries come from a template.
- `SLACK_WEBHOOK_URL` to post alerts for the latest week to Slack. Older weeks are stored but never posted.

## How it works

```mermaid
flowchart TD
    A[Data simulator] --> B[(DuckDB)]
    B --> C[Weekly customer snapshot, last 8 weeks]
    C --> D[Static + numeric + text features, frozen scaling]
    D --> F[k-means, starting from last week's centres]
    F --> G[Match with last week's segments]
    G --> H[Drift checks per segment]
    I[Festival calendar] --> H
    H --> J{Change type}
    J -->|Stable, seasonal, returning| K[Log]
    J -->|Unexpected| L[Slack alert]
    G --> M[Checked summary]
    H --> M
    M --> N[Dashboard]
    K --> N
```

![Weekly patterns](docs/images/weekly_patterns.png)

### Design decisions

- **Drift is measured by last week's segment.** If customers were grouped by their current segment, k-means would hide the problem: people whose COD share jumps would move to a high-COD segment, and every segment would look unchanged.
- **PSI has a noise limit.** With no real change, PSI still grows as segments shrink. The threshold rises with sampling noise, so small segments do not raise false alarms.
- **Festivals are matched by weeks from the festival, not by week number.** Changes are compared from both the start and the end of the window, because weddings and the IPL last a different number of weeks each year.
- **With no earlier year, the label is `seasonal_unverified`** and no alert is sent. This is the main cause of missed problems.
- **A return to the usual level is not an alert.** Weeks inside an open problem are also kept out of the baseline.
- **One problem, one alert.** The same change in several segments is grouped, and a cooldown stops repeats.
- **Statistics detect, the language model only writes.** It sees totals, never customers. Every number it writes is checked against the source, with one retry and then the template.
- **k-means over HDBSCAN.** On three development datasets, HDBSCAN found 2 or 3 clusters, left 18% to 72% of customers unassigned and matched the true groups less well ([figures](docs/evaluation/hdbscan_comparison.json)).
- **No leaks.** The loader drops the true groups before the pipeline starts, and tests confirm that deleting future data changes nothing.

### Festival dates

The simulated period runs from 1 July 2024 to 28 June 2026, so Navratri, Diwali, the wedding season, Holi and the IPL each occur twice after the pipeline starts. The dates were looked up, with sources in [`configs/festivals.yaml`](configs/festivals.yaml).

## Limitations

- The simulator and the detector were written together. Real festivals, problems and reviews are messier, so expect lower scores on real data.
- The simulated reviews are built from short phrases, which may be why neither text method helps. Real reviews could give a different answer. To use the multilingual model, run `pip install -e ".[text]"` and set `text_backend: sentence-transformers`.
- Language model summaries **have not been measured yet**. The number check caught 96% of numbers changed on purpose. The rest happened to match another true number.
- Only clustering and matching were checked on real data ([`evaluation/public_data.py`](evaluation/public_data.py)). Drift alerts were not, because no public dataset has the needed fields and known problems.
- Small groups are hard: most missed COD changes affected the small "new explorers" group.
- The first festival of each kind cannot be judged, so problems in those weeks are missed.
- Segment count stays fixed after the reference weeks. A completely new kind of customer would be absorbed into an existing segment.

## Project layout

| Folder | Contents |
|---|---|
| `configs/` | Settings, festival dates, planted events |
| `src/segmentpulse/` | Simulator, features, segmentation, drift, summaries, alerts, storage |
| `evaluation/` | Scoring, baselines, tuning |
| `dashboard/` | Streamlit app |
| `progress/` | One file per phase: what it covers, what is done, what is next |
| `tests/` | Includes no-future-data tests and an end-to-end Slack test against a local server |

The original plan is in [PROJECT_PLAN.md](PROJECT_PLAN.md).
