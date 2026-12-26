# SegmentPulse

[![GitHub](https://img.shields.io/badge/github-%23121011.svg?style=for-the-badge&logo=github&logoColor=white)](https://github.com/rutujkale/segmentpulse)
[![GitHub stars](https://img.shields.io/github/stars/rutujkale/segmentpulse?style=social)]
[![GitHub forks](https://img.shields.io/github/fortune/rutujkale/segmentpulse)](https://github.com/rutujkale/segmentpulse)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]



**Tracks customer segments week by week and alerts only when a change is not explained by the festival calendar.**

[**Open the online demo**](https://segmentpulse.streamlit.app/) (simulated data, nothing to install)

In Indian e-commerce, Diwali, the wedding season and the IPL move every metric. A drift monitor that reacts to all of them is soon ignored. SegmentPulse compares each change with the same festival a year earlier and alerts only on the rest.

![Two years of alerts in the demo dataset, and the test results](docs/images/result.png)

> **The customers, orders and planted problems are simulated,** for an imaginary Indian D2C brand. The results show how well the method finds known problems, not how it would perform for a real business. One test uses real orders and is marked as such.

## Results

Tested on 30 unseen simulated datasets (10,000 customers and two years each, 203 planted problems in all). Every tuned detector got the same settings search on 12 other datasets. Brackets are 95% intervals.

| | False alerts per year | Problems alerted | Precision | F1 |
|---|---|---|---|---|
| **SegmentPulse** | 1.3 (0.7 to 1.9) | 53% (48 to 58) | 64% (54 to 76) | 0.58 |
| Same detector, no segments (everyone in one group) | 1.6 (1.3 to 2.0) | 56% (50 to 62) | 62% (56 to 69) | 0.59 |
| Same detector, no calendar | 3.1 (2.6 to 3.8) | 62% (56 to 68) | 44% (39 to 50) | 0.52 |
| Same detector, muted during festivals | 1.2 (0.6 to 1.9) | 38% (33 to 44) | 59% (47 to 75) | 0.47 |
| Textbook PSI 0.25, no calendar | 3.4 (3.0 to 3.8) | 54% (48 to 61) | 39% (35 to 44) | 0.45 |

- **59% fewer false alerts** than the same detector without the calendar, at the cost of 9 points of recall. Simply muting alerts during festivals is just as quiet but misses far more.
- **The segments do not find more problems.** With everyone in one group, F1 is 0.59 against 0.58, a difference within chance. What they add is direction: the segments named in an alert hold 31% of customers but 59% of the affected ones, so a team knows whom to look at.
- **After a year of history, the calendar is ahead on both:** in year 2, precision is 67% against 50% and recall 63% against 60%.
- **The first year is the weak spot.** A first Diwali has nothing to be compared with, so those changes go to a review list (about six entries a year, 15% of them real problems). With that list, 70% of problems reach a person.
- **On real orders** ([Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), 36,975 orders), with unchanged settings, it raised one alert in 92 weeks and caught 42 of 100 problems planted in the data. The calendar made little difference there.
- **Review text did not improve the segments,** with TF-IDF or with a multilingual embedding model. I kept the simpler one.

An earlier version of this page reported 82% precision and 0.6 false alerts per year. That came from 10 datasets and was a lucky draw: on 30 others, the same detector reached 65% and 1.1. All four rounds are in the [evaluation report](docs/evaluation/report.md).

## Try it

Needs Python 3.11 or newer. The dashboard opens on a stored demo dataset, so there is nothing to generate first.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS or Linux: source .venv/bin/activate
pip install -e ".[dev]"
python -m segmentpulse dashboard
```

![The first page of the dashboard](docs/images/dashboard.png)

| `python -m segmentpulse ...` | What it does | Time on 4 cores |
|---|---|---|
| `data`, then `pipeline` | Simulates the shop, then runs all weeks | 2 to 3 minutes |
| `pipeline --to 70`, then `pipeline --week 71` | Runs one week at a time, as a weekly job would | seconds per week |
| `evaluate` | Repeats the tests above | about an hour the first time |
| `test` | Runs the tests | 2 to 3 minutes |

`make <command>` does the same. To add summaries written by a language model, or Slack alerts, copy `.env.example` to `.env` and fill in a key for any OpenAI-style API or a Slack webhook. Both are optional.

## How it works

```mermaid
flowchart LR
    A[Orders and reviews<br/>DuckDB] --> B[Weekly customer<br/>features]
    B --> C[k-means from last<br/>week's centres]
    C --> D[Match to last week's<br/>segments: stable IDs]
    D --> E[Drift test per<br/>segment and metric]
    F[Festival calendar] --> E
    E -->|unexplained| G[Slack alert]
    E -->|first festival of its kind| H[Review list]
    E -->|explained| I[Log]
    D --> J[Summary, every<br/>number checked]
    G & H & I & J --> K[Streamlit<br/>dashboard]
```

Four decisions that mattered most ([all of them](docs/METHOD.md)):

1. **Drift is measured on last week's segments.** Grouping by the current segment hides problems: customers whose COD share jumps simply move to a high-COD segment, and every segment looks unchanged.
2. **Segments keep their identity.** Warm-started clusters are matched with the Hungarian algorithm. 81% of customers keep their segment in a quiet week, against 20% without this, and without it the detector raises 22 false alerts a year.
3. **The threshold knows about noise.** PSI grows as segments shrink, even when nothing changed. The limit rises with a chi-squared noise estimate.
4. **Statistics decide, the language model only writes.** It sees totals, never customers, and each number it writes is checked against the source.

**Built with** Python, DuckDB, pandas, scikit-learn, SciPy, Streamlit and Plotly, with pytest and GitHub Actions on Linux and Windows.

## Limitations

- The simulator and the detector were written for each other. Real festivals and problems are messier, so expect lower scores on real data.
- The segments describe behaviour, but only loosely match the simulator's hidden customer types: ARI 0.20, against 0.08 for RFM k-means and 0.44 for a model that is given the answers.
- Two of the 30 datasets account for a third of all false alerts.
- Summaries written by a language model **have not been measured** with a real model. The number check caught 96% of numbers changed on purpose.
- The number of segments is fixed after the first weeks, so a completely new kind of customer would be absorbed into an existing one.

More: [method and design decisions](docs/METHOD.md) · [full evaluation](docs/evaluation/report.md) · [progress by phase](progress/README.md)
