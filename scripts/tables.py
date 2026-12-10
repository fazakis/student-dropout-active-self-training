"""Populate the publication's TeX layout with the reported summary statistics."""

from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATASETS = ["Portugal", "OULAD", "XuetangX"]


def render(name):
    layout = ROOT / "artwork"
    if name == "1":
        text = (layout / "settings.tex").read_text()
    else:
        text = (layout / f"table_{name}.tex.in").read_text()
        means = pd.read_csv(RESULTS / "pooled_f1.csv").sort_values("budget")
        ranks = pd.read_csv(RESULTS / "ranks.csv").set_index("id")
        budgets = pd.read_csv(RESULTS / "label_savings_99.csv")
        metrics = pd.read_csv(RESULTS / "metrics_with_pr.csv")
        if name in ("2", "3", "4", "5"):

            def value(match):
                method, n = match[1], int(match[2])
                if name == "5":
                    return f"{ranks.loc[method, (DATASETS+['overall'])[n]]:.2f}"
                dataset = DATASETS[int(name) - 2]
                row = means.loc[(means.dataset == dataset) & (means.id == method)].iloc[
                    n // 2
                ]
                return f"{row[['mean','std'][n%2]]:.2f}"

            text = re.sub(r"@([^@:]+):(\d+)@", value, text)
        else:
            lines = []
            for line in text.splitlines():
                if "@" not in line:
                    lines.append(line)
                    continue
                method = line.split(" & ")[0].replace("CB", "CatBoost")
                if name == "6":
                    learner, rep = method.split("-")
                    subset = budgets[
                        (budgets.learner == learner) & (budgets.rep == rep)
                    ]
                    values = []
                    for dataset in DATASETS:
                        ratios = (
                            subset[subset.dataset == dataset]
                            .set_index("kind")
                            .first_budget
                        )
                        values.append(
                            " / ".join(
                                "--" if pd.isna(ratios[k]) else f"{ratios[k]:g}"
                                for k in ("ST", "AL", "AL-ST")
                            )
                        )
                    start = 1
                else:
                    n = int(name[1:]) - 1
                    dataset = DATASETS[n % 3]
                    kind, learner, rep = re.fullmatch(
                        r"(ALST|ST|AL)?\(([^)]+)\)-([OD])", method
                    ).groups()
                    ident = "__".join(
                        [
                            ("SUP" if not kind else kind.replace("ALST", "AL-ST")),
                            learner,
                            rep,
                        ]
                    )
                    if n < 3:
                        values = [
                            f"{v:.2f}"
                            for v in means.loc[
                                (means.dataset == dataset) & (means.id == ident), "mean"
                            ]
                        ]
                        start = 1
                    else:
                        ratio = float(line.split(" & ")[1])
                        row = metrics[
                            (metrics.dataset == dataset)
                            & (metrics.id == ident)
                            & (metrics.budget == ratio)
                        ].iloc[0]
                        values = [
                            f"{row[col]:.3f}"
                            for col in ("roc_auc", "pr_auc", "mcc", "balanced_accuracy")
                        ]
                        start = 2
                for j, v in enumerate(values, start):
                    line = line.replace(f"@{j}@", v)
                lines.append(line)
            text = "\n".join(lines) + "\n"
    dest = ROOT / "generated"
    dest.mkdir(exist_ok=True)
    (dest / f"table_{name}.tex").write_text(text)
