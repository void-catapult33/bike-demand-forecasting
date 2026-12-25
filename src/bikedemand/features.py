"""Features for a 24-hour-ahead forecast.

Rule for this file: a feature for hour ``t`` may use rentals up to ``t - 24h``
and nothing later. ``casual`` and ``registered`` sum to the target, so they are
never used as features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 24
TARGET = "cnt"

GROUPS: dict[str, list[str]] = {
    "time of day and day type": ["hr", "weekday", "workingday", "holiday"],
    "season": ["mnth", "season", "doy_sin", "doy_cos"],
    "weather": ["weathersit", "temp", "atemp", "hum", "windspeed"],
    "past demand": [
        "lag_24", "lag_48", "lag_168", "lag_336", "same_hour_4w",
        "level_day", "level_week", "lag_24_rel", "lag_168_rel", "same_hour_4w_rel",
    ],
}
FEATURES = [name for names in GROUPS.values() for name in names]
WARMUP = pd.Timedelta(days=28)


def hourly_demand(df: pd.DataFrame) -> pd.Series:
    """Rentals on a gap-free hourly index.

    The file has no rows with zero rentals; hours without a row are simply
    absent. They are treated as zero here, and only for computing lags.
    """
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    return df[TARGET].reindex(full, fill_value=0).astype(float)


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Return FEATURES + target, one row per observed hour after the warm-up."""
    demand = hourly_demand(df)
    past = demand.shift(HORIZON)  # the newest value known at forecast time

    lags = pd.DataFrame(index=demand.index)
    for hours in (24, 48, 168, 336):
        lags[f"lag_{hours}"] = demand.shift(hours)
    lags["same_hour_4w"] = sum(demand.shift(168 * k) for k in range(1, 5)) / 4
    lags["level_day"] = past.rolling(24).mean()
    lags["level_week"] = past.rolling(168).mean()
    level = np.log1p(lags["level_week"])
    for name in ("lag_24", "lag_168", "same_hour_4w"):
        lags[f"{name}_rel"] = np.log1p(lags[name]) - level

    out = df.join(lags)
    angle = 2 * np.pi * out.index.day_of_year / 365.25
    out["doy_sin"], out["doy_cos"] = np.sin(angle), np.cos(angle)
    out = out.loc[out.index >= df.index.min() + WARMUP, [*FEATURES, TARGET]]
    return out.astype(float)
