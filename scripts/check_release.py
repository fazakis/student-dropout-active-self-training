"""Rebuild every publication display and compare to manuscript-derived checksums."""

import re
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "generated"
RESULTS = ROOT / "results"


def run(script):
    subprocess.run(
        [sys.executable, ROOT / "scripts" / (script + ".py")], cwd=ROOT, check=True
    )


def main():
    run("verify_scores")
    run("analyze_scores")
    checks = json.loads((RESULTS / "display_checksums.json").read_text())
    for name, expected in checks.items():
        path = OUT / name
        run(path.stem)
        data = (
            Image.open(path).convert("RGBA").tobytes()
            if path.suffix == ".png"
            else path.read_bytes()
        )
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} differs from the manuscript")
    for name, keys in {
        "pooled_f1": ["dataset", "id", "budget"],
        "ranks": ["id"],
        "posthoc": ["reference", "other"],
        "contrasts": ["lhs", "rhs"],
        "label_savings_99": ["dataset", "kind", "learner", "rep"],
        "first_budget_tests": [
            "dataset",
            "kind",
            "learner",
            "rep",
            "budget",
            "reference",
        ],
        "corrected_fold_tests": [
            "dataset",
            "kind",
            "learner",
            "rep",
            "budget",
            "reference",
        ],
        "metrics_with_pr": ["dataset", "id", "budget"],
        "label_counts": ["dataset", "budget"],
        "query_mix": ["dataset", "kind", "learner", "rep", "budget"],
        "pseudo_quality": ["dataset", "id", "budget"],
    }.items():

        def read(directory):
            frame = pd.read_csv(directory / (name + ".csv")).drop(
                columns="seconds", errors="ignore"
            )
            return frame.sort_values(keys).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            read(OUT), read(RESULTS), check_dtype=False, atol=1e-10, rtol=1e-10
        )
    assert json.loads((OUT / "omnibus.json").read_text()) == json.loads(
        (RESULTS / "omnibus.json").read_text()
    )
    run("supplements")
    for name, expected in json.loads(
        (RESULTS / "supplement_checksums.json").read_text()
    ).items():
        html = (OUT / (name + ".html")).read_text()
        tables = "".join(re.findall(r"<table .*?</table>", html, re.S))
        if hashlib.sha256(tables.encode()).hexdigest() != expected:
            raise ValueError(f"{name}.html: supplementary table content differs")

    print(
        "Verified 12 tables, 4 figures, all adjusted tests, pooled scores, ranks and diagnostic summaries."
    )


if __name__ == "__main__":
    main()
