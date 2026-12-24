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
from .common import DEV_SEEDS, TEST_SEEDS, VARIANTS, run_many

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


def drift_row(name, s):
    return {
        "Detector": name,
        "Precision": pm(s["precision_mean"], s["precision_sd"], True),
        "Recall": pm(s["recall_mean"], s["recall_sd"], True),
        "Events caught": f"{s['caught']} of {s['events']}",
        "False alerts per year": f"{s['false_per_year']:.1f}",
        "F1 (pooled)": f"{s['pooled_f1']:.2f}",
        "Delay (weeks)": pm(s["delay_mean"], s["delay_sd"], digits=1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retune", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()

    tuned_path = OUT / "tuning.json"
    if args.retune or not tuned_path.exists():
        dev = run_many(DEV_SEEDS)
        best, grid = drift_eval.tune(dev, True)
        best_base, grid_base = drift_eval.tune(dev, False)
        grid.head(20).to_csv(OUT / "tuning_top20.csv", index=False)
        grid_base.head(20).to_csv(OUT / "tuning_no_festival_top20.csv", index=False)
        tuned_path.write_text(
            json.dumps(
                {"dev_seeds": DEV_SEEDS, "ours": best, "no_festival_logic": best_base}, indent=2
            )
        )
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
    results = run_many(TEST_SEEDS, tuple(available))
    by = {v: [r for r in results if r["variant"] == v] for v in available}
    clus = table(results)
    clus.to_csv(OUT / "clustering_by_seed.csv", index=False)

    detectors = {
        "SegmentPulse": {},
        "No festival logic (same tuning effort)": {
            **tuned["no_festival_logic"],
            **NO_FESTIVAL_LOGIC,
        },
        "Textbook PSI 0.25, no festival logic": TEXTBOOK,
    }
    scores = {n: [drift_eval.score(r, o) for r in by["full"]] for n, o in detectors.items()}
    drift = {n: drift_eval.summarise(s) for n, s in scores.items()}
    ablations = ("multilingual", "no_text", "cold_matched", "cold_unmatched")
    for v in [a for a in ablations if a in available]:
        drift[f"ablation:{v}"] = drift_eval.summarise([drift_eval.score(r) for r in by[v]])
    pd.DataFrame(
        [{"detector": n, **{k: v for k, v in x.items() if k not in ("missed", "delays")}}
         for n, s in scores.items() for x in s]
    ).to_csv(OUT / "drift_by_seed.csv", index=False)  # fmt: skip
    missed = pd.DataFrame(
        [(s["seed"], *m) for s in scores["SegmentPulse"] for m in s["missed"]],
        columns=["seed", "change", "affected_group", "strength", "start_week"],
    )
    missed.to_csv(OUT / "missed_events.csv", index=False)

    g = clus.groupby("variant")
    mean, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
    ceiling = [separability(s) for s in TEST_SEEDS[:3]]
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
    ours, base = drift["SegmentPulse"], drift["No festival logic (same tuning effort)"]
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
        f"All data is synthetic. {len(TEST_SEEDS)} test seeds ({TEST_SEEDS[0]} to {TEST_SEEDS[-1]}), "
        f"{cfg['data']['customers']:,} customers and {cfg['data']['weeks']} weeks each, with different "
        f"planted events per seed. Settings were tuned on {len(DEV_SEEDS)} other seeds. Values are "
        f"mean ± standard deviation over seeds. Text backend: `{cfg['features']['text_backend']}`.",
        "",
        "## Drift alerts", "",
        markdown_table([drift_row(n, drift[n]) for n in detectors]), "",
        f"SegmentPulse raised {ours['alerts']} alerts, {ours['false_alerts']} of them false. In the "
        f"{ours['quiet_weeks']} weeks with no festival and no planted event it raised "
        f"{ours['quiet_alert_rate']:.2f} alerts per week, against {base['quiet_alert_rate']:.2f} without "
        "festival logic.", "",
        f"Of the {ours['events'] - ours['caught']} missed events, {ours['blind_misses']} were detected as "
        "changes but labelled `seasonal_unverified`, because they fell in a festival window with no "
        "earlier year to compare with. Those are not alerted by design.", "",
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
        "## Seasonal or unexpected", "", markdown_table(label_rows), "",
        f"Based on {ours['seasonal_rows']} seasonal and {ours['unexpected_rows']} unexpected "
        f"segment-metric-weeks. A further "
        f"{ours['unverified_rows']} were `seasonal_unverified` and are not scored.", "",
        "## Segments", "", markdown_table(clus_rows), "",
        "ARI is 0 for random labels and 1 for a perfect match. The number of segments chosen was "
        f"{int(clus[clus.variant == 'full'].k.min())} to {int(clus[clus.variant == 'full'].k.max())}; "
        "there are six archetypes. Mean silhouette: "
        f"{mean['silhouette']['full']:.2f} (ours), {mean['rfm_silhouette']['full']:.2f} (RFM). Silhouette "
        "is higher for RFM because it has three correlated columns, not because its segments are "
        "closer to the truth.", "",
        "## Stability", "", markdown_table(stab_rows), "",
        "## Removing one part at a time: effect on alerts", "",
        markdown_table([drift_row(n, drift[k]) for n, k in [
            ("Everything", "SegmentPulse"), ("Multilingual embeddings", "ablation:multilingual"),
                        ("Without text", "ablation:no_text"),
            ("Cold start + matching", "ablation:cold_matched"),
            ("Cold start, no matching", "ablation:cold_unmatched"),
            ("Without festival logic", "No festival logic (same tuning effort)")] if k in drift]), "",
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
    (OUT / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    payload = {"drift": drift, "ceiling_ari": ceiling, "summaries": summ,
               "clustering_mean": mean.to_dict(), "clustering_sd": sd.to_dict()}  # fmt: skip
    (OUT / "results.json").write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8"
    )
    print("\n".join(text))


if __name__ == "__main__":
    main()
