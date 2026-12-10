"""Recompute the reported mean and SD from the held-out confusion counts."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_rows(name):
    with (RESULTS / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    counts = defaultdict(list)
    for row in read_rows("fold_results.csv"):
        key = (row["dataset"], row["id"], float(row["budget"]), int(row["repeat"]))
        counts[key].append(row)

    cells = defaultdict(list)
    for (dataset, method, budget, repeat), rows in counts.items():
        assert sorted(int(row["fold"]) for row in rows) == [1, 2, 3, 4, 5]
        tp, fp, fn = (sum(int(row[col]) for row in rows) for col in ("tp", "fp", "fn"))
        cells[dataset, method, budget].append(200 * tp / (2 * tp + fp + fn))

    reference = read_rows("pooled_f1.csv")
    assert len(reference) == len(cells)
    for row in reference:
        key = (row["dataset"], row["id"], float(row["budget"]))
        scores = cells[key]
        assert len(scores) == 3
        for field, value in (("mean", mean(scores)), ("std", stdev(scores))):
            if not isclose(value, float(row[field]), abs_tol=1e-10):
                raise ValueError(
                    f"{key} {field}: computed {value}, expected {row[field]}"
                )
    print(
        f"Verified mean and sample SD for {len(reference)} dataset–method–budget cells."
    )


if __name__ == "__main__":
    main()
