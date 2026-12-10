"""Download the pinned public inputs; restrict extraction to files used by the feature builders."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCES = {
    "Portugal": (
        "https://raw.githubusercontent.com/AlzabidiEissa/SOD-FE_Student_Dropout/d5c598b521b71d8304401fa4f426cce98854c29e/data/portugal_dataset.csv",
        "092a7a537595ab609b749fbbc49e4d7b73b155d2bd5a888dc2f7471e4d807e22",
        DATA / "portugal_dataset.csv",
    ),
    "OULAD": (
        "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
        "f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4",
        DATA / "oulad" / "oulad-uci.zip",
    ),
    "XuetangX": (
        "https://media.githubusercontent.com/media/noonlay/MOOCdata/fe4644fa2d592970ad319a0fd59d81ca7278a999/KDDCUP2015data.7z",
        "dba6afe9562e96c3b6b5c1a243c465e4496b780e3374003d105f887573d01655",
        DATA / "raw" / "KDDCUP2015data.7z",
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(dataset):
    url, expected, target = SOURCES[dataset]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or digest(target) != expected:
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            path = Path(temp) / "download"
            with urllib.request.urlopen(url, timeout=120) as response, path.open(
                "wb"
            ) as stream:
                shutil.copyfileobj(response, stream)
            if digest(path) != expected:
                raise ValueError(f"{dataset}: archive checksum mismatch")
            path.replace(target)
    if dataset == "OULAD":
        import oulad

        with zipfile.ZipFile(target) as archive:
            for name in (
                "assessments",
                "courses",
                "studentAssessment",
                "studentInfo",
                "studentRegistration",
                "studentVle",
            ):
                archive.extract(name + ".csv", target.parent)
        oulad.main()
    if dataset == "XuetangX":
        import py7zr
        import xuetangx

        members = [
            f"KDDCUP2015data/{split}/{name}.csv"
            for split in ("train", "test")
            for name in (
                "date",
                "enrollment_" + split,
                "truth_" + split,
                "log_" + split,
            )
        ]
        with py7zr.SevenZipFile(target) as archive:
            archive.extract(path=target.parent, targets=members)
        xuetangx.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(SOURCES))
    prepare(parser.parse_args().dataset)
