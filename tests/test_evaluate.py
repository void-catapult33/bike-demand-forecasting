import numpy as np
import pytest

from bikedemand.evaluate import TEST_START, bootstrap_mae_difference, folds, metrics
from bikedemand.features import FEATURES, TARGET, build
from bikedemand.models import ConformalInterval, LevelRelative, hgb


def test_metrics_on_known_values():
    m = metrics([10, 20], [12, 16])
    assert m["MAE"] == 3
    assert m["RMSE"] == pytest.approx(np.sqrt(10))
    assert m["WAPE"] == pytest.approx(0.2)
    assert m["bias"] == -1


def test_folds_train_strictly_before_validation(raw):
    dev = build(raw).loc[lambda d: d.index < TEST_START]
    for train, valid in folds(dev):
        assert train.index.max() < valid.index.min()
        assert valid.index.max() < TEST_START


def test_bootstrap_sign_and_order(raw):
    y = raw.loc["2012-09-01":, "cnt"]
    gap = bootstrap_mae_difference(y, y + 10, y + 4)
    assert gap["difference"] == pytest.approx(6)
    assert gap["low"] <= gap["difference"] + 1e-9 and gap["high"] >= gap["difference"] - 1e-9


def test_level_relative_follows_growth(raw):
    """Doubling the recent level should double the forecast."""
    table = build(raw)
    model = LevelRelative(hgb(max_iter=30)).fit(table[["hr", "level_week"]], table[TARGET])
    X = table[["hr", "level_week"]].tail(24)
    top = X.assign(level_week=table["level_week"].max())
    ratio = (model.predict(top.assign(level_week=2 * top["level_week"])) + 1) / (
        model.predict(top) + 1)
    assert ratio == pytest.approx(2, rel=0.02)


def test_conformal_interval_covers(raw):
    table = build(raw)
    fit, cal, new = (table[:"2012-04"], table["2012-05":"2012-07"], table["2012-08":"2012-09"])
    interval = ConformalInterval(0.9, max_iter=60).fit(
        fit[FEATURES], fit[TARGET], cal[FEATURES], cal[TARGET])
    low, high = interval.predict(new[FEATURES])
    assert (low <= high).all()
    assert 0.8 < ((new[TARGET] >= low) & (new[TARGET] <= high)).mean() < 0.98
