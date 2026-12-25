"""A made-up dataset in the same format as hour.csv, so tests need no download."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def csv(tmp_path_factory):
    rng = np.random.default_rng(0)
    index = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")
    index = index.delete(rng.choice(len(index), 100, replace=False))
    hour, working = index.hour.to_numpy(), (index.day_of_week < 5).astype(int)
    temp = 0.5 - 0.3 * np.cos(2 * np.pi * index.day_of_year / 365) + rng.normal(0, 0.05, len(index))
    growth = np.linspace(1, 2, len(index))
    peak = 150 * np.exp(-((hour - 17) ** 2) / 18) * (0.6 + 0.4 * working)
    mean = growth * (20 + peak) * (0.4 + temp)
    registered, casual = rng.poisson(0.8 * mean) + 1, rng.poisson(0.2 * mean)
    df = pd.DataFrame({
        "instant": range(1, len(index) + 1), "dteday": index.strftime("%Y-%m-%d"),
        "season": (index.month % 12 // 3) + 1, "yr": index.year - 2011, "mnth": index.month,
        "hr": hour, "holiday": 0, "weekday": (index.day_of_week + 1) % 7, "workingday": working,
        "weathersit": rng.choice([1, 2, 3], len(index), p=[0.65, 0.27, 0.08]),
        "temp": temp, "atemp": temp, "hum": rng.uniform(0.3, 0.9, len(index)),
        "windspeed": rng.uniform(0, 0.5, len(index)), "casual": casual,
        "registered": registered, "cnt": casual + registered,
    })
    path = tmp_path_factory.mktemp("data") / "hour.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def raw(csv):
    from bikedemand.data import load

    return load(csv)
