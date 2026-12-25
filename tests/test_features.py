import pandas as pd
import pytest

from bikedemand.data import load
from bikedemand.features import FEATURES, build


def test_features_ignore_rentals_inside_the_horizon(raw):
    """Changing any rentals after t-24h must not change the features at t."""
    t = pd.Timestamp("2012-06-15 12:00")
    assert t in raw.index
    changed = raw.copy()
    changed.loc[changed.index > t - pd.Timedelta(hours=24), ["cnt", "casual", "registered"]] = 9999
    pd.testing.assert_series_equal(build(raw).loc[t, FEATURES], build(changed).loc[t, FEATURES])


def test_lags_use_clock_time_despite_missing_hours(raw):
    table = build(raw)
    week_ago = table.index - pd.Timedelta(hours=168)
    expected = raw["cnt"].reindex(week_ago).fillna(0).to_numpy()
    assert (table["lag_168"].to_numpy() == expected).all()


def test_no_target_components_and_no_gaps(raw):
    assert not {"cnt", "casual", "registered"} & set(FEATURES)
    assert not build(raw).isna().any().any()


def test_load_rejects_inconsistent_counts(csv, tmp_path):
    df = pd.read_csv(csv)
    df.loc[0, "cnt"] += 1
    df.to_csv(tmp_path / "hour.csv", index=False)
    with pytest.raises(ValueError, match="does not equal cnt"):
        load(tmp_path / "hour.csv")
