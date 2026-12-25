"""python -m evaluation.report [--retune]

Without --retune, the settings in config.yaml are scored on the test seeds. With it, the
grid search on development seeds runs first and its choice is printed and stored.
"""

from __future__ import annotations

import argparse
import json
from importlib.util import find_spec

import numpy as np
import pandas as pd

from segmentpulse.config import ROOT, load_config

from . import drift_eval, summary_eval
from .baseline import NO_FESTIVAL_LOGIC, TEXTBOOK
from .clustering_eval import separability, table
from .common import ABLATION_SEEDS, DEV_SEEDS, TEST_SEEDS, VARIANTS, run_many

OUT = ROOT / "docs" / "evaluation"


def pm(mean, sd, pct=False, digits=2):
    if pct:
        return f"{100 * mean:.0f}% ± {100 * sd:.0f}"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def markdown_table(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


OURS, PLAIN = "SegmentPulse", "Same detector, no calendar"
ONE_GROUP = "Same detector, no segments"
MUTE, TEXTBOOK_NAME = "Same detector, muted during festivals", "Textbook PSI 0.25, no calendar"
# (seeds, precision, recall, false alerts per year, F1): what each round first reported,
# all datasets added together. Rounds 1 to 3 led to a change, so they are not the result.
ROUNDS = [
    ("1", "201 to 210", "first version", "first_round"),
    ("2", "301 to 310", "match festivals from their end, ignore returns to normal", "second_round"),
    ("3", "401 to 430", "judge the weeks after a festival, add the review list", "third_round"),
]


def interval(x: dict, kind: str = "pct", signed: bool = False) -> str:
    """'64% (54 to 76)': the value and its 95% bootstrap interval."""
    k, d = (100, 0) if kind == "pct" else (1, 2 if kind == "f1" else 1)
    plus = "+" if signed else ""
    unit = ("%" if not signed else " points") if kind == "pct" else ""
    lo, hi = (f"{k * x[e]:{plus}.{d}f}" for e in ("low", "high"))
    return f"{k * x['value']:{plus}.{d}f}{unit} ({lo} to {hi})"


def drift_row(name, s, ci):
    return {
        "Detector": name,
        "Precision": interval(ci["precision"]),
        "Recall": interval(ci["recall"]),
        "Events caught": f"{s['caught']} of {s['events']}",
        "False alerts per year": interval(ci["false_per_year"], "rate"),
        "F1": interval(ci["f1"], "f1"),
        "Delay (weeks)": pm(s["delay_mean"], s["delay_sd"], digits=1),
    }


def difference_row(name, d):
    return {
        "SegmentPulse against": name,
        "Precision": interval(d["precision"], signed=True),
        "Recall": interval(d["recall"], signed=True),
        "False alerts per year": interval(d["false_per_year"], "rate", True),
        "F1": interval(d["f1"], "f1", True),
    }


def real_drift_text(real: dict) -> list[str]:
    rows = [
        {
            "Detector": n,
            "Alerts on the untouched orders": f"{d['untouched_alerts']} "
            f"({d['untouched_alerts_in_season']} in season)",
            "Planted problems alerted": f"{d['caught']} of {real['runs']}",
            "Alerted or on the review list": f"{d['surfaced']} of {real['runs']}",
        }
        for n, d in real["detectors"].items()
    ]
    return [
        "",
        "## Alerts on real orders",
        "",
        f"The same real orders, {real['weeks']} weeks, with the settings tuned on simulated data and "
        "October to New Year marked as the season. Nobody labelled this history, so the first "
        f"column is a count, not a score. For the other columns, {real['runs']} runs each plant one "
        "problem in the real orders (30% to 60% fewer orders, or baskets 30% to 60% smaller, for four "
        "to six weeks). It counts as caught only if the untouched orders do not raise the same alert. "
        "The calendar changes little here: there is only one season with an earlier year to compare "
        "with, and it raises few alerts either way.",
        "",
        markdown_table(rows),
    ]


def segments_text(value: dict) -> list[str]:
    d, x = value["difference"], value["direction"]
    return [
        "",
        "## What the segments add to the alerts",
        "",
        "**They do not help to find problems.** With every customer in one group, and settings tuned "
        "the same way, the detector does about as well:",
        "",
        markdown_table([drift_row(ONE_GROUP, value["one_group"], value["intervals"])]),
        "",
        f"SegmentPulse against it: F1 {interval(d['f1'], 'f1', True)}, false alerts per year "
        f"{interval(d['false_per_year'], 'rate', True)}. Both intervals include 0.",
        "",
        f"**They show whom a problem affects.** {x['alerts']} correct alerts were about a problem that "
        "hit one customer type. The segments named in those alerts held "
        f"{100 * x['share_of_customers_named']:.0f}% of all customers but "
        f"{100 * x['share_of_affected_named']:.0f}% of the affected type. That type made up "
        f"{100 * x['affected_in_named']:.0f}% of the named segments, against "
        f"{100 * x['affected_overall']:.0f}% of all customers, and was over-represented in "
        f"{x['better_than_chance']} of the {x['alerts']} alerts. It barely works for the small "
        "`new_explorers` type.",
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retune", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()

    tuned_path = OUT / "tuning.json"
    if args.retune or not tuned_path.exists():
        dev = run_many(DEV_SEEDS)
        best = {}
        for mode, name in [("ours", ""), ("no_festival_logic", "_no_festival"), ("mute", "_mute")]:
            best[mode], grid = drift_eval.tune(dev, mode)
            grid.head(20).to_csv(OUT / f"tuning{name}_top20.csv", index=False)
        tuned_path.write_text(json.dumps({"dev_seeds": DEV_SEEDS, **best}, indent=2) + "\n")
    tuned = json.loads(tuned_path.read_text())
    different = {
        k: (v, cfg["drift"][k.split(".")[1]])
        for k, v in tuned["ours"].items()
        if cfg["drift"][k.split(".")[1]] != v
    }
    if different:
        print(f"Note: config.yaml differs from the tuned values (tuned, config): {different}")

    # The multilingual model is an optional install, so its row is skipped without it.
    has_model = find_spec("sentence_transformers") is not None
    available = [v for v in VARIANTS if v != "multilingual" or has_model]
    unseen = run_many(TEST_SEEDS)
    results = run_many(ABLATION_SEEDS, tuple(available))
    by = {v: [r for r in results if r["variant"] == v] for v in available}
    clus = table(results)
    clus.to_csv(OUT / "clustering_by_seed.csv", index=False)

    detectors = {
        OURS: {},
        PLAIN: {**tuned["no_festival_logic"], **NO_FESTIVAL_LOGIC},
        MUTE: tuned["mute"],
        TEXTBOOK_NAME: TEXTBOOK,
    }
    scores = {n: [drift_eval.score(r, o) for r in unseen] for n, o in detectors.items()}
    drift = {n: drift_eval.summarise(s) for n, s in scores.items()}
    ci = {n: drift_eval.intervals(s) for n, s in scores.items()}
    diff = {n: drift_eval.intervals(scores[OURS], s) for n, s in scores.items() if n != OURS}
    ablations = {"Everything": ("full", {}), "Multilingual embeddings": ("multilingual", {}),
                 "Without text": ("no_text", {}), "Cold start + matching": ("cold_matched", {}),
                 "Cold start, no matching": ("cold_unmatched", {}),
                 "Without the calendar": ("full", detectors[PLAIN])}  # fmt: skip
    ablation_rows = []
    for name, (variant, o) in ablations.items():
        if variant in available:
            part = [drift_eval.score(r, o) for r in by[variant]]
            drift[f"ablation:{name}"] = drift_eval.summarise(part)
            ablation_rows.append(
                drift_row(name, drift[f"ablation:{name}"], drift_eval.intervals(part))
            )
    pd.DataFrame(
        [{"detector": n, **{k: v for k, v in x.items() if k not in ("missed", "delays")}}
         for n, s in scores.items() for x in s]
    ).to_csv(OUT / "drift_by_seed.csv", index=False)  # fmt: skip
    missed = pd.DataFrame(
        [(s["seed"], *m) for s in scores[OURS] for m in s["missed"]],
        columns=["seed", "change", "affected_group", "strength", "start_week"],
    )
    missed.to_csv(OUT / "missed_events.csv", index=False)

    g = clus.groupby("variant")
    mean, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
    ceiling = [separability(s) for s in ABLATION_SEEDS[:3]]
    summ = summary_eval.evaluate()

    def crow(name, variant, col="ari"):
        return {
            "Features": name,
            "ARI vs true archetype": pm(mean[col][variant], sd[col][variant], digits=3),
        }

    clus_rows = [
        crow("Full vector (static + numeric + text)", "full"),
        *(
            [crow("Full vector, multilingual embeddings instead of TF-IDF", "multilingual")]
            if has_model
            else []
        ),
        crow("Without review text or rating", "no_text"),
        crow("Rating only, no text embedding", "rating_only"),
        crow("Without static fields", "no_static"),
        crow("Baseline: RFM k-means, own best k", "full", "rfm_ari"),
        crow("Baseline: RFM k-means, same k as ours", "full", "rfm_same_k_ari"),
        {"Features": "Supervised ceiling (uses the true labels)",
         "ARI vs true archetype": pm(np.mean(ceiling), np.std(ceiling, ddof=1), digits=3)},
    ]  # fmt: skip
    stab_rows = [
        {
            "Setup": n,
            "Customers keeping their segment, quiet weeks": pm(
                mean["keep_quiet"][v], sd["keep_quiet"][v], True
            ),
        }
        for n, v in [
            ("Warm start + matching (ours)", "full"),
            ("Cold start + matching", "cold_matched"),
            ("Cold start, no matching", "cold_unmatched"),
        ]
    ]
    ours, base = drift[OURS], drift[PLAIN]
    worst = sorted((s["false_alerts"] for s in scores[OURS]), reverse=True)
    round_rows = []
    for number, seeds, change, folder in ROUNDS:
        first = json.loads((OUT / folder / "headline.json").read_text(encoding="utf-8"))
        round_rows.append({"Round": number, "Test seeds": seeds, "What was new": change, **{
            "Precision": f"{100 * first['precision']:.0f}%", "Recall": f"{100 * first['recall']:.0f}%",
            "False alerts per year": f"{first['false_per_year']:.1f}", "F1": f"{first['f1']:.2f}"}})  # fmt: skip
    round_rows.append({"Round": "**4 (result)**", "Test seeds": f"{TEST_SEEDS[0]} to {TEST_SEEDS[-1]}",
        "What was new": "treat a change that undoes another as a recovery",
        "Precision": f"{100 * ci[OURS]['precision']['value']:.0f}%",
        "Recall": f"{100 * ci[OURS]['recall']['value']:.0f}%",
        "False alerts per year": f"{ours['false_per_year']:.1f}",
        "F1": f"{ours['pooled_f1']:.2f}"})  # fmt: skip
    label_rows = [
        {
            "Labels on changes flagged as significant": "SegmentPulse",
            "Seasonal changes not called unexpected": f"{100 * ours['seasonal_correct']:.0f}%",
            "Unexpected changes called unexpected": f"{100 * ours['unexpected_correct']:.0f}%",
            "Balanced accuracy": f"{100 * ours['balanced_label_accuracy']:.0f}%",
            "Plain accuracy": f"{100 * ours['label_accuracy']:.0f}%",
        },
        {
            "Labels on changes flagged as significant": 'Always "unexpected"',
            "Seasonal changes not called unexpected": "0%",
            "Unexpected changes called unexpected": "100%",
            "Balanced accuracy": "50%",
            "Plain accuracy": f"{100 * ours['always_unexpected_accuracy']:.0f}%",
        },
    ]
    text = [
        "# Evaluation report",
        "",
        f"All data is synthetic, except in the last two sections. Alerts are scored on "
        f"{len(TEST_SEEDS)} unseen datasets (seeds {TEST_SEEDS[0]} to {TEST_SEEDS[-1]}), "
        f"{cfg['data']['customers']:,} customers and {cfg['data']['weeks']} weeks each, with different "
        f"planted problems in each. Settings were tuned on {len(DEV_SEEDS)} other datasets, with the "
        "same grid search for every tuned detector. Brackets are 95% bootstrap intervals over "
        f"datasets. Text backend: `{cfg['features']['text_backend']}`.",
        "",
        "## Drift alerts", "",
        markdown_table([drift_row(n, drift[n], ci[n]) for n in detectors]), "",
        "The same comparison as differences, on the same datasets. An interval that does not "
        "include 0 is a difference that chance alone is unlikely to explain.", "",
        markdown_table([difference_row(n, d) for n, d in diff.items()]), "",
        f"SegmentPulse raised {ours['alerts']} alerts, {ours['false_alerts']} of them false. Two of the "
        f"{len(TEST_SEEDS)} datasets account for {sum(worst[:2])} of those. In the "
        f"{ours['quiet_weeks']} weeks with no festival and no planted event it raised "
        f"{ours['quiet_alert_rate']:.2f} alerts per week, against {base['quiet_alert_rate']:.2f} without "
        "the calendar.", "",
        "### Review list", "",
        f"Changes in a festival with no earlier year to compare with are not alerted. They go on a "
        f"review list: {ours['reviews_per_year']:.1f} entries per year, of which "
        f"{100 * ours['true_reviews'] / ours['reviews']:.0f}% are real problems. Counting that list, "
        f"{ours['surfaced']} of {ours['events']} problems ({100 * ours['surfaced_recall']:.0f}%) reach a "
        f"person, against {ours['caught']} ({100 * ours['caught'] / ours['events']:.0f}%) through alerts "
        "alone.", "",
        "### All rounds", "",
        "The detector was changed after each earlier round, so each round used datasets it had "
        "never seen. Round 2 looked much better than it was: with only 10 datasets it was a lucky "
        "draw. The same detector on the 30 datasets of round 3 reached 65% precision, 48% recall "
        "and 1.1 false alerts per year. That is why there are now 30 datasets and intervals.", "",
        markdown_table(round_rows), "",
        "### Year 2", "",
        "Year 2 only, when last year's festivals are available to compare with (pooled over seeds):",
        "",
        markdown_table(
            [
                {
                    "Detector": n,
                    "Precision": f"{100 * drift[n]['year2_precision']:.0f}%",
                    "Recall": f"{100 * drift[n]['year2_recall']:.0f}%",
                    "Events": drift[n]["year2_events"],
                }
                for n in detectors
            ]
        ),
        "",
        "### Seasonal or unexpected", "", markdown_table(label_rows), "",
        f"Based on {ours['seasonal_rows']} seasonal and {ours['unexpected_rows']} unexpected "
        f"segment-metric-weeks. A further "
        f"{ours['unverified_rows']} were `seasonal_unverified` and are not scored.", "",
        "## Segments", "",
        f"Measured on seeds {ABLATION_SEEDS[0]} to {ABLATION_SEEDS[-1]}, mean ± standard deviation. The "
        "segmentation has not changed since those were first used.", "",
        markdown_table(clus_rows), "",
        "ARI is 0 for random labels and 1 for a perfect match. The number of segments chosen was "
        f"{int(clus[clus.variant == 'full'].k.min())} to {int(clus[clus.variant == 'full'].k.max())}; "
        "there are six archetypes. Mean silhouette: "
        f"{mean['silhouette']['full']:.2f} (ours), {mean['rfm_silhouette']['full']:.2f} (RFM). Silhouette "
        "is higher for RFM because it has three correlated columns, not because its segments are "
        "closer to the truth.", "",
        "## Stability", "", markdown_table(stab_rows), "",
        "## Removing one part at a time: effect on alerts", "",
        f"On seeds {ABLATION_SEEDS[0]} to {ABLATION_SEEDS[-1]}, which an earlier version was scored on. "
        "Compare the rows with each other, not with the result above.", "",
        markdown_table(ablation_rows), "",
        "## Summaries", "",
    ]  # fmt: skip
    if "template" in summ:
        text += [
            f"- Template: {100 * summ['template']['match_share']:.1f}% of {summ['template']['numbers']:,} "
            f"numbers match the source, over {summ['summaries']} summaries.",
            f"- Number check: when one number per summary was changed on purpose, "
            f"{100 * summ['corrupted']['caught_share']:.1f}% of {summ['corrupted']['tried']} changes were caught.",
            "- LLM: not measured, because no API key was available."
            if not summ["llm"]
            else f"- LLM: {100 * summ['llm']['match_share']:.1f}% of {summ['llm']['numbers']} numbers match, "
            f"over {summ['llm']['summaries']} summaries.",
        ]
    else:
        text.append(f"- {summ['note']}")
    value_path = OUT / "segments_value.json"
    if value_path.exists():
        text += segments_text(json.loads(value_path.read_text(encoding="utf-8")))
    real_path = OUT / "public_data.json"
    if real_path.exists():
        real = json.loads(real_path.read_text(encoding="utf-8"))
        text += [
            "",
            "## Real orders: Online Retail II",
            "",
            f"{real['orders']:,} real orders from {real['first']} to {real['last']}, followed over "
            f"{real['weeks']} weeks with {real['k']} segments. The dataset has no true groups, so this "
            "shows only that segments can be followed on real behaviour, not that they are correct.",
            "",
            markdown_table(
                [
                    {"Setup": n, "Customers keeping their segment": f"{100 * real[k]:.0f}%"}
                    for n, k in [
                        ("Warm start + matching (ours)", "keep_warm_matched"),
                        ("Cold start + matching", "keep_cold_matched"),
                        ("Cold start, no matching", "keep_cold_unmatched"),
                    ]
                ]
            ),
        ]
    drift_path = OUT / "real_drift.json"
    if drift_path.exists():
        text += real_drift_text(json.loads(drift_path.read_text(encoding="utf-8")))
    (OUT / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    payload = {"drift": drift, "intervals": ci, "differences": diff, "ceiling_ari": ceiling, "summaries": summ,
               "clustering_mean": mean.to_dict(), "clustering_sd": sd.to_dict()}  # fmt: skip
    (OUT / "results.json").write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8"
    )
    print("\n".join(text))


if __name__ == "__main__":
    main()
