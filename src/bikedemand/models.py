"""Candidate models. Every one maps FEATURES to an hourly rental count."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import FEATURES

SEED = 0


class SeasonalNaive(RegressorMixin, BaseEstimator):
    """Same hour, one week earlier."""

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        return X["lag_168"].to_numpy()


class LevelRelative(RegressorMixin, BaseEstimator):
    """Model demand relative to last week's average level.

    Trees cannot predict above the range they were trained on, and this system
    was growing quickly. The wrapped model learns log(demand) - log(level), and
    the level is added back when predicting, so growth passes through.
    """

    def __init__(self, base):
        self.base = base

    def fit(self, X, y):
        self.base_ = clone(self.base).fit(X, np.log1p(y) - np.log1p(X["level_week"]))
        return self

    def predict_log(self, X):
        return self.base_.predict(X) + np.log1p(X["level_week"].to_numpy())

    def predict(self, X):
        return np.clip(np.expm1(self.predict_log(X)), 0, None)


def _hour_by_daytype(X):
    return pd.DataFrame({"slot": X["hr"] + 24 * X["workingday"]})


def _linear_features(columns):
    skewed = [
        c for c in ("lag_24", "lag_48", "lag_168", "lag_336", "same_hour_4w",
                    "level_day", "level_week") if c in columns
    ]
    onehot = [c for c in ("weekday", "mnth", "weathersit") if c in columns]
    rest = [c for c in columns if c not in {*skewed, *onehot, "hr", "season"}]
    return ColumnTransformer([
        ("slot", make_pipeline(
            FunctionTransformer(_hour_by_daytype), OneHotEncoder(handle_unknown="ignore")
        ), ["hr", "workingday"]),
        ("onehot", OneHotEncoder(handle_unknown="ignore"), onehot),
        ("log", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), skewed),
        ("num", StandardScaler(), rest),
    ])


def hgb(**params):
    defaults = dict(max_iter=400, learning_rate=0.05, min_samples_leaf=30,
                    early_stopping=False, random_state=SEED)
    return HistGradientBoostingRegressor(**{**defaults, **params})


def candidates(columns=tuple(FEATURES)) -> dict[str, BaseEstimator]:
    return {
        "Seasonal naive": SeasonalNaive(),
        "Ridge (log target)": TransformedTargetRegressor(
            make_pipeline(_linear_features(columns), Ridge(alpha=1.0)),
            func=np.log1p, inverse_func=np.expm1),
        "Poisson regression": make_pipeline(
            _linear_features(columns), PoissonRegressor(alpha=1e-3, max_iter=1000)),
        "Random forest": RandomForestRegressor(
            300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED),
        "Boosting (Poisson loss)": hgb(loss="poisson"),
        "Boosting (level-relative)": LevelRelative(hgb()),
    }


class ConformalInterval:
    """Prediction intervals from quantile boosting plus conformal calibration.

    Two quantile models give a raw interval. Its misses on a held-out
    calibration period set how far to widen (or narrow) it, in log space so the
    correction is proportional to demand. (Conformalized quantile regression,
    Romano et al., 2019.)
    """

    def __init__(self, coverage: float = 0.9, **params):
        self.coverage = coverage
        tail = (1 - coverage) / 2
        self.low = LevelRelative(hgb(loss="quantile", quantile=tail, **params))
        self.high = LevelRelative(hgb(loss="quantile", quantile=1 - tail, **params))

    def fit(self, X, y, X_cal, y_cal):
        self.low.fit(X, y)
        self.high.fit(X, y)
        log_y = np.log1p(np.asarray(y_cal))
        miss = np.maximum(self.low.predict_log(X_cal) - log_y,
                          log_y - self.high.predict_log(X_cal))
        rank = min(1.0, np.ceil((len(miss) + 1) * self.coverage) / len(miss))
        self.margin_ = float(np.quantile(miss, rank, method="higher"))
        return self

    def predict(self, X, calibrated: bool = True):
        margin = self.margin_ if calibrated else 0.0
        low = np.expm1(self.low.predict_log(X) - margin)
        high = np.expm1(self.high.predict_log(X) + margin)
        return np.clip(np.minimum(low, high), 0, None), np.clip(np.maximum(low, high), 0, None)
