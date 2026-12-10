"""Outcome-blind aggregation of the pinned KDD Cup mirror's observation logs."""

from pathlib import Path
import hashlib, json, datetime
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data/raw/KDDCUP2015data"
EVENTS = ["problem", "video", "access", "wiki", "discussion", "navigate", "page_close"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = BASE / "data" / "prepared"
    out.mkdir(exist_ok=True)
    enroll = []
    labels = []
    dates = []
    for split in ["train", "test"]:
        e = pd.read_csv(RAW / split / f"enrollment_{split}.csv")
        e["archive_split"] = split
        enroll.append(e)
        labels.append(
            pd.read_csv(
                RAW / split / f"truth_{split}.csv",
                header=None,
                names=["enrollment_id", "dropout"],
            )
        )
        dates.append(pd.read_csv(RAW / split / "date.csv"))
    pd.testing.assert_frame_equal(dates[0], dates[1])
    e = pd.concat(enroll).sort_values("enrollment_id").reset_index(drop=True)
    t = pd.concat(labels).set_index("enrollment_id")
    assert (
        e.enrollment_id.is_unique
        and t.index.is_unique
        and set(e.enrollment_id) == set(t.index)
    )
    d = dates[0].set_index("course_id")
    start = pd.to_datetime(e.course_id.map(d["from"]))
    end = pd.to_datetime(e.course_id.map(d["to"]))
    duration = (end - start).dt.days.to_numpy() + 1
    assert set(duration) == {30}, set(duration)
    n = len(e)
    pos = pd.Series(np.arange(n), index=e.enrollment_id)
    counts = np.zeros((n, len(EVENTS)), dtype=np.int64)
    daily = np.zeros((n, 30), dtype=np.int64)
    sources = np.zeros((n, 2), dtype=np.int64)
    audit = []
    for split in ["train", "test"]:
        path = RAW / split / f"log_{split}.csv"
        a = {
            "file": str(path.relative_to(BASE)),
            "raw_rows": 0,
            "outside_observation_rows": 0,
            "retained_rows": 0,
            "events": {},
            "sources": {},
        }
        for c in pd.read_csv(path, chunksize=250000):
            required = {"enrollment_id", "time", "source", "event"}
            assert required <= set(c)
            assert not c[list(required)].isna().any().any()
            ix = c.enrollment_id.map(pos)
            assert not ix.isna().any()
            ix = ix.to_numpy(dtype=int)
            when = pd.to_datetime(c.time, format="ISO8601")
            day = (
                (when.dt.normalize().to_numpy() - start.to_numpy()[ix])
                .astype("timedelta64[D]")
                .astype(int)
            )
            valid = (day >= 0) & (day < duration[ix])
            a["raw_rows"] += len(c)
            a["outside_observation_rows"] += int((~valid).sum())
            a["retained_rows"] += int(valid.sum())
            a["minimum_relative_day"] = min(
                a.get("minimum_relative_day", 10000), int(day.min())
            )
            a["maximum_relative_day"] = max(
                a.get("maximum_relative_day", -10000), int(day.max())
            )
            ev = c.event.astype(str).str.lower()
            so = c.source.astype(str).str.lower()
            assert set(ev) <= set(EVENTS), set(ev)
            assert set(so) <= {"server", "browser"}, set(so)
            for k, v in ev.value_counts().items():
                a["events"][k] = a["events"].get(k, 0) + int(v)
            for k, v in so.value_counts().items():
                a["sources"][k] = a["sources"].get(k, 0) + int(v)
            ec = ev.map({s: i for i, s in enumerate(EVENTS)}).to_numpy()
            sc = so.map({"server": 0, "browser": 1}).to_numpy()
            np.add.at(counts, (ix[valid], ec[valid]), 1)
            np.add.at(daily, (ix[valid], day[valid]), 1)
            np.add.at(sources, (ix[valid], sc[valid]), 1)
        audit.append(a)
        print(split, a, flush=True)
    total = daily.sum(axis=1)
    active = (daily > 0).sum(axis=1)
    has = active > 0
    first = np.where(has, np.argmax(daily > 0, axis=1), -1)
    last = np.where(has, 29 - np.argmax((daily > 0)[:, ::-1], axis=1), -1)
    courses = sorted(d.index)
    code = {s: i for i, s in enumerate(courses)}
    x = pd.DataFrame(
        {"course_id": e.course_id.map(code).to_numpy(), "events_total": total}
    )
    for j, name in enumerate(EVENTS):
        x["events_" + name] = counts[:, j]
    x["events_server"] = sources[:, 0]
    x["events_browser"] = sources[:, 1]
    x["active_days"] = active
    x["first_activity_day"] = first
    x["last_activity_day"] = last
    x["activity_span_days"] = np.where(has, last - first + 1, 0)
    x["days_since_last_activity"] = np.where(has, 29 - last, 30)
    x["events_per_active_day"] = total / np.maximum(active, 1)
    x["maximum_daily_events"] = daily.max(axis=1)
    for k, (a, b) in enumerate([(0, 7), (7, 14), (14, 21), (21, 30)], 1):
        x[f"window{k}_events"] = daily[:, a:b].sum(axis=1)
    x["no_activity"] = (~has).astype(int)
    x["observation_days"] = duration
    assert x.shape == (96408, 24) and np.array_equal(counts.sum(axis=1), total)
    assert (
        np.array_equal(sources.sum(axis=1), total) and np.isfinite(x.to_numpy()).all()
    )
    # Labels are joined only after construction of every feature.
    y = t.loc[e.enrollment_id, "dropout"].to_numpy(dtype=int)
    assert set(y) == {0, 1}
    groups = pd.factorize(e.username, sort=True)[0]
    x.to_csv(out / "xuetangx_features.csv", index=False)
    np.savez_compressed(
        out / "xuetangx_targets_groups.npz",
        y=y,
        groups=groups,
        source=e.enrollment_id.to_numpy(),
    )
    m = {
        "dataset": "XuetangX",
        "n": n,
        "raw_rows": n,
        "unique_students": int(e.username.nunique()),
        "courses": len(courses),
        "features": x.shape[1],
        "dropout": int(y.sum()),
        "non_dropout": int((y == 0).sum()),
        "dropout_percentage": 100 * float(y.mean()),
        "columns": list(x.columns),
        "input_sha256": sha(out / "xuetangx_features.csv"),
        "target": "1 = no logged course activity in the following 10-day prediction window; 0 = activity present",
        "row_unit": "one learner-course enrollment",
        "observation": "Only supplied raw log events within each course from/to dates (30 days, inclusive)",
        "source_repository": "https://github.com/noonlay/MOOCdata",
        "source_commit": "fe4644fa2d592970ad319a0fd59d81ca7278a999",
        "archive_sha256": sha(BASE / "data/raw/KDDCUP2015data.7z"),
        "source_files_sha256": {
            str(q.relative_to(RAW)): sha(q) for q in RAW.rglob("*.csv")
        },
        "official_definition": "https://www.biendata.net/competition/kddcup2015/",
        "category_codebooks": {"course_id": courses},
        "log_audit": audit,
        "raw_log_rows": sum(v["raw_rows"] for v in audit),
        "outside_observation_log_rows": sum(
            v["outside_observation_rows"] for v in audit
        ),
        "missing_cells": int(x.isna().sum().sum()),
        "zero_activity_enrollments": int((~has).sum()),
        "feature_duplicate_rows": int(x.duplicated().sum()),
        "duplicates_removed": 0,
        "enrolled_excluded": 0,
        "excluded_predictors": [
            "enrollment_id",
            "username",
            "dropout",
            "archive_split",
            "future-period logs",
        ],
        "archive_train_test_overlap_students": 8077,
        "sampling": "All 96,408 labeled enrollments supplied by this mirror retained; original archive train/test recombined before new student-disjoint folds. Mirror cohort selection not documented.",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (out / "xuetangx_manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print("DATA READY", n, "rows", x.shape[1], "features", flush=True)


if __name__ == "__main__":
    main()
