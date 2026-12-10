from pathlib import Path
import html, json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
D = ROOT / "generated"
D.mkdir(exist_ok=True)


def writepage(name, title, intro, sections):
    parts = []
    nav = []
    for i, (h, desc, frame) in enumerate(sections):
        nav.append(f'<a href="#s{i}">{html.escape(h)}</a>')
        if "id" in frame:
            frame = frame.copy()
            frame["id"] = frame.id.str.replace(
                "AL-ST__", "ALST__", regex=False
            ).str.replace("__", " / ", regex=False)
        parts.append(
            f'<section id="s{i}"><h2>{html.escape(h)}</h2><p>{html.escape(desc)}</p><div>'
            + frame.to_html(index=False, na_rep="—", float_format=lambda v: f"{v:.5g}")
            + "</div></section>"
        )
    (D / name).write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'
        + title
        + "</title><style>body{max-width:76rem;margin:auto;padding:2rem;font:16px/1.5 system-ui;color:#162536}section{margin:2.5rem 0}section div{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:.25rem .55rem;border-bottom:1px solid #ddd}th{background:#e8f1f7}tr:nth-child(even){background:#f8fafc}nav a{margin-right:1rem}a{color:#145484}</style><main><h1>"
        + title
        + "</h1><p>"
        + intro
        + "</p><nav>"
        + " · ".join(nav)
        + "</nav>"
        + "".join(parts)
        + "</main></html>"
    )


def read(f):
    return pd.read_csv(OUT / (f + ".csv"))


meta = "Supplement to <i>Combining Active Learning and Self-Training for Student Dropout Prediction</i>. OULAD results use the fixed day-60 cohort; Portugal and XuetangX use their original results. "
writepage(
    "tables.html",
    "supporting results",
    meta
    + "O = original inputs; D = original inputs plus the training-referenced Deep SVDD score. SUP = supervised fit on a random permutation prefix.",
    [
        (
            "F1 by budget",
            "Mean and sample SD (%) across three seed-specific pooled out-of-fold F1 scores.",
            read("pooled_f1"),
        ),
        (
            "Additional metrics",
            "Unweighted mean across 15 outer folds. PR-AUC is trapezoidal area; average precision is shown separately. MCC and balanced accuracy use the selected threshold.",
            read("metrics_with_pr").dropna(subset=["pr_auc"]),
        ),
        (
            "Labels for 99% of full supervision",
            "Smallest evaluated percentage, using unrounded means. A dash means not reached. Target is F1 in percent.",
            read("label_savings_99"),
        ),
        (
            "Pseudo-label quality",
            "Final fit, seed 42, original inputs. Accepted and correct counts sum over five overlapping training folds at each budget; accuracy is their ratio. Not counts of distinct people.",
            read("pseudo_quality").drop(columns="seconds"),
        ),
        (
            "Query composition",
            "Counts sum over 15 folds. Positive-class shares are shown as fractions. Pool means the entire remaining pool immediately before acquisition, including the selected batch.",
            read("query_mix"),
        ),
        (
            "OULAD held-out class counts",
            "Original student-grouped partitions, restricted to retained enrolments.",
            pd.read_csv(OUT / "oulad_fold_counts.csv"),
        ),
        (
            "Detector and trivial baselines",
            "AUC uses the percentile score as recorded (higher = more anomalous); trivial F1 is in percent.",
            read("deep_svdd_trivial").merge(read("deep_times"), on=["dataset", "fold"]),
        ),
        (
            "Label-count ranges",
            "Minimum and maximum number of revealed labels across outer training folds.",
            read("label_counts"),
        ),
    ],
)
writepage(
    "tests.html",
    "statistical comparisons",
    meta
    + "All tests are two-sided where applicable. Dataset–budget blocks reuse three datasets; do not treat them as 13 independent studies.",
    [
        (
            "Omnibus test",
            "Friedman with tie correction and Iman–Davenport F correction, 13 blocks × 18 configurations. Based on the two-decimal means.",
            pd.DataFrame([json.loads((OUT / "omnibus.json").read_text())]),
        ),
        (
            "Mean ranks",
            "Descriptive ranks from unrounded cell means. Overall weights each budget equally; equal_dataset first averages budgets within each dataset.",
            read("ranks"),
        ),
        (
            "Against the best-ranked configuration",
            "Exact Wilcoxon signed-rank tests; Holm family of 17.",
            read("posthoc"),
        ),
        (
            "Planned contrasts",
            "Exact signed-rank tests with tied ranks, zero differences omitted; Holm family of 21. n counts paired blocks before zero removal. Differences are percentage points.",
            read("contrasts"),
        ),
        (
            "First-budget ST versus supervised",
            "Paired fold differences; corrected resampled t with 14 degrees of freedom. holm_first is the 18-test adjustment.",
            read("first_budget_tests").drop(columns=["holm"]),
        ),
        (
            "Corrected fold tests",
            "Mean paired fold F1 difference (percentage points); SE = paired SD × sqrt(1/15 + mean test/train size ratio). Separate Holm families for full-label and same-budget passive references.",
            read("corrected_fold_tests"),
        ),
    ],
)
