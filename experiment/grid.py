"""Replay every published trajectory serially, sharing each outer fold's detector fit."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--detector-python", required=True)
    parser.add_argument("--dataset", choices=["Portugal", "OULAD", "XuetangX"])
    args = parser.parse_args()
    datasets = [args.dataset] if args.dataset else ["Portugal", "OULAD", "XuetangX"]
    for dataset, seed, fold, rep, learner, kind in product(
        datasets,
        (42, 137, 2026),
        range(1, 6),
        ("O", "D"),
        ("LR", "RF", "CatBoost"),
        ("SUP", "ST", "AL", "AL-ST"),
    ):
        subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("run.py"),
                dataset,
                kind,
                learner,
                rep,
                "--seed",
                str(seed),
                "--fold",
                str(fold),
                "--detector-python",
                args.detector_python,
            ],
            check=True,
        )
