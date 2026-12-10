"""Replay a paper configuration on a pinned outer partition without loading held-out labels during fitting."""

import argparse
import hashlib
import json
import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[variable] = "1"
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEEDS = (42, 137, 2026)


def make_estimator(learner, seed):
    if learner == "LR":
        return LogisticRegression(C=100, max_iter=1000, random_state=seed)
    if learner == "RF":
        return RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, n_jobs=1, random_state=seed
        )
    return CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3,
        boosting_type="Plain",
        loss_function="Logloss",
        thread_count=1,
        task_type="CPU",
        verbose=False,
        random_seed=seed,
        allow_writing_files=False,
    )


def fit(x, masked, args, seed):
    known = np.flatnonzero(masked >= 0)
    if len(np.unique(masked[known])) == 1:
        return DummyClassifier(strategy="constant", constant=masked[known][0]).fit(
            x[known], masked[known]
        )
    model = make_estimator(args.learner, seed)
    if args.kind in ("ST", "AL-ST"):
        return SelfTrainingClassifier(estimator=model, threshold=0.90, max_iter=10).fit(
            x, masked
        )
    return model.fit(x[known], masked[known])


def probability(model, x):
    if 1 not in model.classes_:
        return np.zeros(len(x))
    return model.predict_proba(x)[:, list(model.classes_).index(1)]


def calibrated_fit(x, masked, args, seed):
    known = np.flatnonzero(masked >= 0)
    counts = np.bincount(masked[known], minlength=2)
    threshold = 0.5
    if counts.min() >= 2:
        size = min(max(4, int(np.ceil(0.2 * len(known)))), len(known) - 2)
        _, valid = train_test_split(
            known, test_size=size, stratify=masked[known], random_state=seed + 77
        )
        valid.sort()
        calibration = masked.copy()
        calibration[valid] = -1
        scores = probability(fit(x, calibration, args, seed), x[valid])
        threshold = min(
            np.arange(1, 10) / 10,
            key=lambda t: (
                -f1_score(masked[valid], scores > t, zero_division=0),
                abs(t - 0.5),
                -t,
            ),
        )
    return fit(x, masked, args, seed), threshold


def dataset(name):
    if name == "Portugal":
        data = pd.read_csv(DATA / "portugal_dataset.csv").drop_duplicates()
        data = data.loc[data.Target != "Enrolled"].copy()
        y = data.pop("Target").map({"Dropout": 1, "Graduate": 0}).to_numpy()
        return (
            data.drop(
                columns=["Educational_special_needs", "International", "Nationality"]
            ).astype(float),
            y,
        )
    prefix = DATA / "prepared" / name.lower()
    return (
        pd.read_csv(str(prefix) + "_features.csv"),
        np.load(str(prefix) + "_targets_groups.npz")["y"],
    )


def features(data, train, test, args, seed):
    imp = SimpleImputer(strategy="median")
    standard = StandardScaler()
    a = standard.fit_transform(imp.fit_transform(data.iloc[train]))
    b = standard.transform(imp.transform(data.iloc[test]))
    if args.rep == "D":
        if not args.detector_python:
            raise ValueError(
                "D requires --detector-python (the Python 3.10 environment)."
            )
        cache = ROOT / "generated" / "detector"
        cache.mkdir(parents=True, exist_ok=True)
        signature = hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest()[:16]
        result = cache / f"{args.dataset}-{seed}-{signature}.npz"
        if not result.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                directory = Path(temp)
                np.savez(directory / "base.npz", O_train=a, O_test=b)
                (directory / "meta.json").write_text(
                    json.dumps({"estimator_seed": seed})
                )
                subprocess.run(
                    [
                        args.detector_python,
                        Path(__file__).with_name("detector.py"),
                        directory,
                    ],
                    check=True,
                )
                (directory / "deepod.npz").replace(result)
        with np.load(result) as scores:
            a = np.column_stack([a, scores["train"]])
            b = np.column_stack([b, scores["test"]])
    final = StandardScaler().fit(a)
    return final.transform(a), final.transform(b)


def run(args):
    torch.set_num_threads(1)
    data, target = dataset(args.dataset)
    test = np.load(Path(__file__).with_name(args.dataset + "_splits.npz"))[
        f"s{args.seed}_f{args.fold}"
    ]
    train = np.setdiff1d(np.arange(len(data)), test)
    seed = args.seed * 100 + args.fold
    x, xt = features(data, train, test, args, seed)
    y = target[train]
    order = np.random.default_rng(seed + 10000).permutation(len(train))
    known = np.zeros(len(train), dtype=bool)
    ratios = [0.1, 0.25, 0.5, 1, 2] if args.dataset == "XuetangX" else [10, 20, 40, 60]
    if args.kind == "SUP":
        ratios.append(100)
    method = "__".join([args.kind, args.learner, args.rep])
    reference = pd.read_csv(ROOT / "results/fold_results.csv")
    reports = []
    for step, ratio in enumerate(ratios):
        previous = known.copy()
        count = int(
            (Decimal(str(ratio)) * len(x) / 100).to_integral_value(
                rounding=ROUND_CEILING
            )
        )
        if step and args.kind in ("AL", "AL-ST"):
            pool = np.flatnonzero(~known)
            p = np.clip(probability(model, x[pool]), 1e-12, 1 - 1e-12)
            probs = torch.from_numpy(np.column_stack([1 - p, p]))
            rank = (probs * probs.log()).sum(1).sort().indices.numpy()
            known[pool[rank[: count - known.sum()]]] = True
        else:
            known[order[:count]] = True
        masked = np.full(len(x), -1)
        masked[known] = y[known]
        model, threshold = calibrated_fit(x, masked, args, seed)
        test_scores = probability(model, xt)
        pred = test_scores > threshold
        report = {
            "budget": ratio,
            "threshold": float(threshold),
            "n_labels": int(known.sum()),
            "queries": int((known & ~previous).sum()),
            "query_positives": int(y[known & ~previous].sum()),
            "pool": int((~previous).sum()),
            "pool_positives": int(y[~previous].sum()),
            "test_scores_at_or_above_0.10": int((test_scores >= 0.1).sum()),
            "test_score_quartiles": np.quantile(
                test_scores, [0.25, 0.5, 0.75]
            ).tolist(),
        }
        if hasattr(model, "transduction_"):
            accepted = (~known) & (model.transduction_ >= 0)
            report.update(
                accepted=int(accepted.sum()),
                correct=int((model.transduction_[accepted] == y[accepted]).sum()),
                positive_pseudo_labels=int(model.transduction_[accepted].sum()),
            )
        reports.append(report)
        observed = confusion_matrix(target[test], pred, labels=[0, 1]).ravel()
        row = reference.loc[
            (reference.dataset == args.dataset)
            & (reference.id == method)
            & (reference.budget == ratio)
            & (reference["repeat"] == SEEDS.index(args.seed))
            & (reference.fold == args.fold)
        ].iloc[0]
        print(
            args.dataset,
            method,
            args.seed,
            args.fold,
            ratio,
            threshold,
            observed.tolist(),
            float(f1_score(target[test], pred)),
            flush=True,
        )
        np.testing.assert_array_equal(
            observed, row[["tn", "fp", "fn", "tp"]].to_numpy(dtype=int)
        )
        assert threshold == row.threshold and count == row.n_labels
        if args.until == ratio:
            break
    output = ROOT / "generated" / "fits" / args.dataset / f"{args.seed}-{args.fold}"
    output.mkdir(parents=True, exist_ok=True)
    (output / (method + ".json")).write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["Portugal", "OULAD", "XuetangX"])
    parser.add_argument("kind", choices=["SUP", "AL", "ST", "AL-ST"])
    parser.add_argument("learner", choices=["LR", "RF", "CatBoost"])
    parser.add_argument("rep", choices=["O", "D"])
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--until", type=float)
    parser.add_argument("--detector-python")
    run(parser.parse_args())
