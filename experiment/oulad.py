"""Outcome-blind, per-enrollment retrospective inputs from the public OULAD tables."""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import hashlib

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


RAW = ROOT / "data/oulad"
OUT = BASE / "data" / "prepared"
KEY = ["code_module", "code_presentation", "id_student"]
# Fixed public codebooks, not encoders fitted on train/test rows or target values.
CATEGORIES = {
    "code_module": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"],
    "code_presentation": ["2013B", "2013J", "2014B", "2014J"],
    "gender": ["F", "M"],
    "region": [
        "East Anglian Region",
        "East Midlands Region",
        "Ireland",
        "London Region",
        "North Region",
        "North Western Region",
        "Scotland",
        "South East Region",
        "South Region",
        "South West Region",
        "Wales",
        "West Midlands Region",
        "Yorkshire Region",
    ],
    "highest_education": [
        "No Formal quals",
        "Lower Than A Level",
        "A Level or Equivalent",
        "HE Qualification",
        "Post Graduate Qualification",
    ],
    "imd_band": [
        "0-10%",
        "10-20",
        "20-30%",
        "30-40%",
        "40-50%",
        "50-60%",
        "60-70%",
        "70-80%",
        "80-90%",
        "90-100%",
    ],
    "age_band": ["0-35", "35-55", "55<="],
    "disability": ["N", "Y"],
}


def main():
    OUT.mkdir(exist_ok=True)
    students = pd.read_csv(RAW / "studentInfo.csv")
    assert len(students) == 32593 and not students.duplicated(KEY).any()
    assert set(students.final_result) == {"Pass", "Distinction", "Fail", "Withdrawn"}
    reg = pd.read_csv(
        RAW / "studentRegistration.csv",
        usecols=KEY + ["date_registration", "date_unregistration"],
        na_values=["?"],
    )
    cohort = students.merge(reg, on=KEY, how="left", sort=False, validate="one_to_one")
    keep = (
        (cohort.date_registration <= 60)
        & (cohort.date_unregistration.isna() | (cohort.date_unregistration > 60))
        & ~((cohort.final_result == "Withdrawn") & cohort.date_unregistration.isna())
    )
    source = np.flatnonzero(keep)
    students = students.iloc[source].copy()
    target = (students.final_result == "Withdrawn").astype(int).to_numpy()
    groups = students.id_student.to_numpy()
    x = students[
        KEY
        + [
            "gender",
            "region",
            "highest_education",
            "imd_band",
            "age_band",
            "num_of_prev_attempts",
            "studied_credits",
            "disability",
        ]
    ].copy()
    reg = pd.read_csv(
        RAW / "studentRegistration.csv",
        usecols=KEY + ["date_registration"],
        na_values=["?"],
    )
    x = x.merge(reg, on=KEY, how="left", validate="one_to_one", sort=False)
    courses = pd.read_csv(RAW / "courses.csv").rename(
        columns={"module_presentation_length": "scheduled_course_days"}
    )
    x = x.merge(courses, on=KEY[:2], how="left", validate="many_to_one", sort=False)
    v = pd.read_csv(
        RAW / "studentVle.csv", usecols=KEY + ["date", "sum_click", "id_site"]
    )
    v = v[v.date <= 60]
    va = (
        v.groupby(KEY, sort=False)
        .agg(
            vle_total_clicks=("sum_click", "sum"),
            vle_active_days=("date", "nunique"),
            vle_distinct_sites=("id_site", "nunique"),
            vle_first_day=("date", "min"),
            vle_last_day=("date", "max"),
        )
        .reset_index()
    )
    va["days_since_last_activity"] = 60 - va.pop("vle_last_day")
    va["vle_clicks_per_active_day"] = va.vle_total_clicks / va.vle_active_days
    x = x.merge(va, on=KEY, how="left", validate="one_to_one", sort=False)
    del v, va
    a = pd.read_csv(RAW / "studentAssessment.csv", na_values=["?"])
    am = pd.read_csv(RAW / "assessments.csv", na_values=["?"])
    a = a[a.date_submitted <= 60]
    a = a.merge(am, on="id_assessment", how="left", validate="many_to_one")
    assert a.code_module.notna().all()
    a["days_late"] = a.date_submitted - a.date
    a["weighted_score"] = a.score * a.weight
    a["observed_weight"] = a.weight.where(a.score.notna())
    aa = (
        a.groupby(KEY, sort=False)
        .agg(
            assessment_submissions=("id_assessment", "size"),
            assessment_scored=("score", "count"),
            assessment_mean_score=("score", "mean"),
            assessment_min_score=("score", "min"),
            assessment_max_score=("score", "max"),
            assessment_mean_days_late=("days_late", "mean"),
            assessment_banked_count=("is_banked", "sum"),
            assessment_weighted_sum=("weighted_score", "sum"),
            assessment_weight_sum=("observed_weight", "sum"),
        )
        .reset_index()
    )
    aa["assessment_weighted_mean_score"] = (
        aa.assessment_weighted_sum / aa.assessment_weight_sum.replace(0, np.nan)
    )
    aa = aa.drop(columns=["assessment_weighted_sum", "assessment_weight_sum"])
    x = x.merge(aa, on=KEY, how="left", validate="one_to_one", sort=False)
    assert len(x) == len(students) and np.array_equal(x.id_student, groups)
    x["no_vle_activity"] = x.vle_total_clicks.isna().astype(int)
    x["no_assessment_submission"] = x.assessment_submissions.isna().astype(int)
    zeros = [
        "vle_total_clicks",
        "vle_active_days",
        "vle_distinct_sites",
        "vle_clicks_per_active_day",
        "assessment_submissions",
        "assessment_scored",
        "assessment_banked_count",
    ]
    x[zeros] = x[zeros].fillna(0)
    x = x.drop(columns=["id_student"])
    for c, values in CATEGORIES.items():
        observed = set(x[c].dropna()) - {"?"}
        assert observed <= set(values), (c, observed - set(values))
        x[c] = (
            x[c]
            .map({value: i for i, value in enumerate(values)})
            .fillna(-1)
            .astype(int)
        )
    assert not any(
        c in x for c in ["final_result", "Target", "id_student", "date_unregistration"]
    )
    x.to_csv(OUT / "oulad_features.csv", index=False)
    np.savez_compressed(
        OUT / "oulad_targets_groups.npz", y=target, groups=groups, source=source
    )
    info = dict(
        dataset="OULAD",
        raw_rows=len(cohort),
        excluded=int((~keep).sum()),
        n=len(x),
        unique_students=len(np.unique(groups)),
        features=x.shape[1],
        dropout=int(target.sum()),
        non_dropout=int((target == 0).sum()),
        duplicates_removed=0,
        enrolled_excluded=0,
        columns=list(x.columns),
        input_sha256=sha(OUT / "oulad_features.csv"),
        target="Withdrawn=1; Pass/Distinction/Fail=0; course withdrawal, not degree dropout",
        row_unit="one student-module-presentation enrollment",
        prediction_timing="day 60; only retained enrolments and observations through the cutoff",
        source_url="https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
        source_doi="10.24432/C5KK69",
        license="CC BY 4.0",
        source_files_sha256={p.name: sha(p) for p in RAW.glob("*.csv")},
        zip_sha256=sha(RAW / "oulad-uci.zip"),
        category_codebooks=CATEGORIES,
        missing_cells=int(x.isna().sum().sum()),
        feature_duplicate_rows=int(x.duplicated().sum()),
        missing_policy="Absent activity/submission counts=0; missing nominal categories=-1; remaining numeric missing values imputed from outer training fold only",
        excluded_predictors=["id_student", "final_result", "date_unregistration"],
        final_result_counts={
            str(k): int(v) for k, v in students.final_result.value_counts().items()
        },
    )
    (OUT / "oulad_manifest.json").write_text(json.dumps(info, indent=2))
    print(
        json.dumps(
            {
                k: info[k]
                for k in [
                    "n",
                    "unique_students",
                    "features",
                    "dropout",
                    "non_dropout",
                    "missing_cells",
                    "feature_duplicate_rows",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
