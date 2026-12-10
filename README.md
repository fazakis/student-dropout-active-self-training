# Combining Active Learning and Self-Training for Student Dropout Prediction: A Multi-Dataset Evaluation with Deep SVDD-Based Feature Augmentation

Reproduction package for the manuscript by Nikos Fazakis, Georgios Kostopoulos and Sotiris Kotsiantis. The reference manuscript has SHA-256 `f035fb1e976550f01b8098be5942e8445c1bf4d6846ad58c10437878d32055b3`.

## Reproduce the paper without training

Use Linux x86-64 and CPython 3.12. The CPU versions of the numerical libraries matter when reproducing model fits. No dataset downloads are needed to regenerate the paper displays or supplementary results.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_release.py
```

The check regenerates each display in `generated/` and checks the TeX, schematic and figure pixels against the manuscript. It also recomputes the pooled F1 scores, their standard deviations, statistical tests and diagnostic summaries. Numerical agreement is checked on the underlying results, not just the printed values.

| Display | Command |
|---|---|
| Table 1: configuration settings | `python scripts/table_1.py` |
| Table 2: Portugal F1 | `python scripts/table_2.py` |
| Table 3: day-60 OULAD F1 | `python scripts/table_3.py` |
| Table 4: XuetangX F1 | `python scripts/table_4.py` |
| Table 5: mean ranks | `python scripts/table_5.py` |
| Table 6: smallest budget attaining 99% of full-supervision F1 | `python scripts/table_6.py` |
| Table A1: Portugal passive baseline | `python scripts/table_A1.py` |
| Table A2: OULAD passive baseline | `python scripts/table_A2.py` |
| Table A3: XuetangX passive baseline | `python scripts/table_A3.py` |
| Table A4: Portugal additional metrics | `python scripts/table_A4.py` |
| Table A5: OULAD additional metrics | `python scripts/table_A5.py` |
| Table A6: XuetangX additional metrics | `python scripts/table_A6.py` |
| Figure 1: framework (schematic artwork) | `python scripts/figure_1.py` |
| Figure 2: logistic regression | `python scripts/figure_2.py` |
| Figure 3: random forest | `python scripts/figure_3.py` |
| Figure 4: CatBoost | `python scripts/figure_4.py` |
| Supplementary comparison and statistical pages | `python scripts/supplements.py` |

## Datasets and experiment replay

Retrieve the data locally; the repository contains no raw student records. The download script verifies the pinned archive checksum before constructing features.

```bash
python experiment/download.py Portugal
python experiment/download.py OULAD
python experiment/download.py XuetangX
```

- **Portugal:** the [UCI dataset](https://doi.org/10.24432/C5MC89), using the study's [pinned CSV](https://github.com/AlzabidiEissa/SOD-FE_Student_Dropout/tree/d5c598b521b71d8304401fa4f426cce98854c29e/data). The target is Dropout vs Graduate; Enrolled is excluded. Features include grades through semester two.
- **OULAD:** the [Open University Learning Analytics Dataset](https://doi.org/10.24432/C5KK69). The 26,253 eligible enrolments are registered by day 60, have no unregistration by day 60, and have a known unregistration date if the outcome is Withdrawn. Activity and assessment features stop at day 60. The positive class has 3,837 withdrawals.
- **XuetangX:** the [pinned KDD Cup 2015 mirror](https://github.com/noonlay/MOOCdata/tree/fe4644fa2d592970ad319a0fd59d81ca7278a999). Features use the 30-day observation window; the positive class has no activity in the subsequent ten days.

The compressed split files contain only test positions in the reconstructed dataset, not student identifiers. Seeds are 42, 137 and 2026, with five folds each. OULAD uses the student-grouped assignments restricted to the eligible cohort. O means original inputs; D adds the fold-trained Deep SVDD percentile score. SUP fits a supervised model to a prefix of the same random permutation used by ST. AL and AL-ST expand their labelled sets using entropy queries. Positive-class predictions use a strict greater-than test at the selected threshold.

```bash
python experiment/run.py Portugal AL-ST LR O --seed 42 --fold 1 --until 20
```

The runner compares each budget's label count, selected cutoff and all four held-out confusion counts against the released fold row. It writes query and pseudo-label summaries under `generated/fits/`. Use the separate CPython 3.10 environment for D. It runs the exact [DeepOD fork](https://github.com/makinno/DeepOD_FL/tree/807f0ea37e4d5e534bdace9a26f3c4acd79c89a0) on CPU, without labels. Detector scores are reused within a fold.

```bash
python3.10 -m venv .venv-detector
.venv-detector/bin/python -m pip install -r requirements-detector.txt
python experiment/run.py OULAD ST CatBoost D --seed 42 --fold 1 --until 10 --detector-python .venv-detector/bin/python
python experiment/grid.py --detector-python .venv-detector/bin/python
```

**Compute:** the recorded single-thread classifier fitting and calibration times sum to 1.03 h (Portugal), 6.26 h (OULAD) and 22.24 h (XuetangX). These exclude downloads, process startup, preprocessing and file I/O; they are not wall-clock guarantees for the serial CLI. Median single-thread Deep SVDD fit-and-score times on an Intel Core i9-14900 are 2.19, 16.73 and 74.19 s per outer partition, respectively.

## Files and statistical units

- `experiment/`: feature construction, fixed splits, model fitting, threshold selection and replay.
- `results/fold_results.csv`: 4,950 dataset/configuration/budget/seed/fold rows. `repeat` is the index of the seed in (42, 137, 2026). Mean F1 is the average of three seed-specific F1 scores, each computed after pooling the five test-fold confusion matrices. SD is the sample SD of those three scores.
- `results/fold_pr_auc.csv`, `fold_query_counts.csv`, `pseudo_fold_counts.csv`: held-out PR areas and counts behind the diagnostics. Accepted pseudo-label totals sum overlapping training folds; they are not counts of unique students.
- `results/oulad_probability_checks.csv`: fold-level probability distributions and threshold counts from the 10% CatBoost comparison. `results/deep_svdd_trivial.csv` and `deep_times.csv`: held-out anomaly-score AUC, always-positive F1 and timing per partition.
- `scripts/analyze_scores.py`: paired comparisons, Holm corrections and ranks. The omnibus test uses the printed two-decimal means across 13 dataset–budget blocks; the descriptive ranks use unrounded scores. The earliest budget reaching 99% is descriptive, not an equivalence test.
- `artwork/`: the framework illustration, settings and typesetting layouts; table values are filled from the released results.
- `CITATION.cff` identifies the authors and manuscript. The MIT license covers author-owned release code. Third-party software and datasets retain their respective licenses and attributions.

## CPU smoke checks

From a clean clone, using seed 42 and outer fold 1, all six budget evaluations below reproduce the shipped confusion counts, selected thresholds and label counts. The F1 values here refer to **one test fold**, not the manuscript's three-seed means.

```bash
python experiment/run.py Portugal SUP LR O --until 10
python experiment/run.py Portugal AL-ST LR O --until 20
python experiment/run.py OULAD ST CatBoost D --until 10 --detector-python .venv-detector/bin/python
python experiment/run.py XuetangX AL RF O --until .25
```

| Dataset / configuration | Labels (%) | Cutoff | TN / FP / FN / TP | Withdrawal or dropout F1 (%) |
|---|---:|---:|---|---:|
| Portugal SUP(LR)-O | 10 | 0.5 | 413 / 28 / 53 / 232 | 85.14 |
| Portugal ALST(LR)-O | 10 | 0.7 | 418 / 23 / 59 / 226 | 84.64 |
| Portugal ALST(LR)-O | 20 | 0.3 | 412 / 29 / 43 / 242 | 87.05 |
| OULAD ST(CB)-D | 10 | 0.2 | 4452 / 32 / 717 / 23 | 5.79 |
| XuetangX AL(RF)-O | 0.1 | 0.4 | 1445 / 2692 / 256 / 15223 | 91.17 |
| XuetangX AL(RF)-O | 0.25 | 0.6 | 2623 / 1514 / 1034 / 14445 | 91.90 |
