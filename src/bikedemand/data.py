"""Download, load and validate the UCI Bike Sharing dataset."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

COLUMNS = [
    "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt",
]


def download(dest: Path) -> Path:
    """Fetch hour.csv into ``dest`` unless it is already there."""
    path = dest / "hour.csv"
    if path.exists():
        return path
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    path.write_bytes(archive.read("hour.csv"))
    return path


def load(path: Path) -> pd.DataFrame:
    """Read hour.csv, check it, and index it by timestamp."""
    raw = pd.read_csv(path)
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"hour.csv is missing columns: {sorted(missing)}")
    df = raw[COLUMNS].copy()
    df.index = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df.index.name = "timestamp"
    validate(df)
    return df.sort_index()


def validate(df: pd.DataFrame) -> None:
    if df.isna().any().any():
        raise ValueError("unexpected missing values")
    if df.index.has_duplicates:
        raise ValueError("duplicate timestamps")
    if (df["cnt"] < 0).any():
        raise ValueError("negative rental counts")
    if not (df["casual"] + df["registered"] == df["cnt"]).all():
        raise ValueError("casual + registered does not equal cnt")
