"""Time-ordered splits, metrics and uncertainty on the differences."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone

from .features import TARGET

TEST_START = pd.Timestamp("2012-09-01")
CALIBRATION_START = pd.Timestamp("2012-07-01")
# Each fold trains on everything before `start` and validates on [start, end).
FOLDS = [
    (pd.Timestamp("2012-01-01"), pd.Timestamp("2012-03-01")),
    (pd.Timestamp("2012-03-01"), pd.Timestamp("2012-05-01")),
    (pd.Timestamp("2012-05-01"), pd.Timestamp("2012-07-01")),
    (pd.Timestamp("2012-07-01"), pd.Timestamp("2012-09-01")),
]


def metrics(y, pred) -> dict[str, float]:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    error = pred - y
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error**2).mean())),
        "WAPE": float(np.abs(error).sum() / y.sum()),
        "RMSLE": float(np.sqrt(((np.log1p(pred.clip(0)) - np.log1p(y)) ** 2).mean())),
        "bias": float(error.mean()),
        "R2": float(1 - (error**2).sum() / ((y - y.mean()) ** 2).sum()),
    }


def folds(data: pd.DataFrame) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    for start, end in FOLDS:
        yield data[data.index < start], data[(data.index >= start) & (data.index < end)]


def cross_validate(model, data: pd.DataFrame, columns: list[str]) -> list[float]:
    """MAE on each fold."""
    scores = []
    for train, valid in folds(data):
        fitted = clone(model).fit(train[columns], train[TARGET])
        scores.append(metrics(valid[TARGET], fitted.predict(valid[columns]))["MAE"])
    return scores


def bootstrap_mae_difference(y: pd.Series, a, b, n: int = 2000, seed: int = 0) -> dict:
    """MAE(a) - MAE(b) with a 95% interval, resampling whole weeks.

    Errors in neighbouring hours and days move together, so resampling single
    hours would make the interval far too narrow.
    """
    y_values = y.to_numpy()
    gap = np.abs(np.asarray(a) - y_values) - np.abs(np.asarray(b) - y_values)
    week = (y.index - y.index.min()).days // 7
    weekly = pd.DataFrame({"gap": gap, "week": week}).groupby("week")["gap"].agg(["sum", "count"])
    picks = np.random.default_rng(seed).integers(0, len(weekly), (n, len(weekly)))
    means = weekly["sum"].to_numpy()[picks].sum(1) / weekly["count"].to_numpy()[picks].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"difference": float(gap.mean()), "low": float(low), "high": float(high)}


def grouped_importance(model, X, y, groups, repeats: int = 10, seed: int = 0) -> dict[str, float]:
    """Rise in MAE when a whole feature group is shuffled together.

    Shuffling correlated features one at a time understates them, because the
    model reads the same signal from a neighbour.
    """
    rng = np.random.default_rng(seed)
    base = metrics(y, model.predict(X))["MAE"]
    result = {}
    for name, columns in groups.items():
        rises = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[columns] = X[columns].to_numpy()[rng.permutation(len(X))]
            rises.append(metrics(y, model.predict(shuffled))["MAE"] - base)
        result[name] = float(np.mean(rises))
    return result
