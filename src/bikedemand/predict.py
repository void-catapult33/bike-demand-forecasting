"""Print the saved model's forecast for one day in the dataset.

    python -m bikedemand.predict 2012-11-14
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from . import data
from .features import FEATURES, TARGET, build


def forecast(day: str, csv: Path, model_path: Path) -> pd.DataFrame:
    table = build(data.load(csv))
    rows = table[table.index.normalize() == pd.Timestamp(day)]
    if rows.empty:
        raise SystemExit(f"No data for {day}. Choose a day from {table.index.min():%Y-%m-%d} "
                         f"to {table.index.max():%Y-%m-%d}.")
    saved = joblib.load(model_path)
    low, high = saved["interval"].predict(rows[FEATURES])
    out = pd.DataFrame({"forecast": saved["model"].predict(rows[FEATURES]),
                        "low": low, "high": high, "actual": rows[TARGET]})
    return out.round().astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("day", help="YYYY-MM-DD; days from 2012-09-01 were not used in training")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    args = parser.parse_args()
    print(forecast(args.day, data.download(args.data_dir), args.model).to_string())


if __name__ == "__main__":
    main()
