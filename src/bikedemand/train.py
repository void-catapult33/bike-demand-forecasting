"""Run the whole experiment: select, tune, test, explain, write the report.

    python -m bikedemand.train            # full run
    python -m bikedemand.train --quick    # fewer tuning trials
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler

from . import data, plots
from .evaluate import (
    CALIBRATION_START,
    TEST_START,
    bootstrap_mae_difference,
    cross_validate,
    grouped_importance,
    metrics,
)
from .features import FEATURES, GROUPS, TARGET, build
from .models import SEED, ConformalInterval, LevelRelative, candidates, hgb

SEARCH_SPACE = {
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "max_iter": [200, 400, 700],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [10, 20, 40, 80],
    "l2_regularization": [0.0, 1.0, 10.0],
    "max_features": [0.3, 0.5, 1.0],
    "loss": ["squared_error", "absolute_error"],
}
TUNED = "Boosting (level-relative, tuned)"
SANDY = ("2012-10-29", "2012-10-30")


def tune(dev: pd.DataFrame, trials: int) -> tuple[dict, list[float]]:
    options = list(ParameterSampler(SEARCH_SPACE, trials, random_state=SEED))
    scores = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(cross_validate)(LevelRelative(hgb(**params)), dev, FEATURES)
        for params in options
    )
    best = int(np.argmin([np.mean(s) for s in scores]))
    return options[best], scores[best]


def run(csv: Path, out: Path, model_dir: Path, trials: int) -> dict:
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    raw = data.load(csv)
    table = build(raw)
    dev, test = table[table.index < TEST_START], table[table.index >= TEST_START]
    X_dev, y_dev, X_test, y_test = dev[FEATURES], dev[TARGET], test[FEATURES], test[TARGET]

    # 1. Compare and tune with cross-validation on the development period only.
    models = candidates()
    cv = {name: cross_validate(model, dev, FEATURES) for name, model in models.items()}
    params, cv[TUNED] = tune(dev, trials)
    models[TUNED] = LevelRelative(hgb(**params))
    selected = min(cv, key=lambda name: np.mean(cv[name]))
    print("cross-validation MAE:", {k: round(float(np.mean(v)), 1) for k, v in cv.items()})
    print("selected:", selected)

    # 2. Refit everything on the development period and score the test period.
    fitted = {name: clone(model).fit(X_dev, y_dev) for name, model in models.items()}
    preds = {name: model.predict(X_test) for name, model in fitted.items()}
    scores = {name: metrics(y_test, pred) for name, pred in preds.items()}
    gaps = {
        name: bootstrap_mae_difference(y_test, pred, preds[selected])
        for name, pred in preds.items() if name != selected
    }

    # 3. Intervals: quantile models see data up to the calibration window.
    fit = dev[dev.index < CALIBRATION_START]
    cal = dev[dev.index >= CALIBRATION_START]
    keep = {k: v for k, v in params.items() if k != "loss"}
    interval = ConformalInterval(0.9, **keep).fit(
        fit[FEATURES], fit[TARGET], cal[FEATURES], cal[TARGET])
    intervals = {}
    months = y_test.index.strftime("%Y-%m")
    for label, calibrated in (("raw", False), ("calibrated", True)):
        low, high = interval.predict(X_test, calibrated)
        inside = (y_test >= low) & (y_test <= high)
        intervals[label] = {
            "coverage": float(inside.mean()),
            "mean_width": float((high - low).mean()),
            "coverage_by_month": inside.groupby(months).mean().to_dict(),
        }

    # 4. What matters, and where it fails.
    ablation = {}
    for label, dropped in {
        "all features": [],
        "without weather": GROUPS["weather"],
        "without season": GROUPS["season"],
        "without weather or season": GROUPS["weather"] + GROUPS["season"],
        "without past demand (except weekly level)": [
            c for c in GROUPS["past demand"] if c != "level_week"],
    }.items():
        columns = [c for c in FEATURES if c not in dropped]
        ablation[label] = float(np.mean(cross_validate(models[TUNED], dev, columns)))
    groups_importance = grouped_importance(fitted[TUNED], X_test, y_test, GROUPS)

    result = pd.DataFrame(
        {"cnt": y_test, "pred": preds[selected], "low": low, "high": high,
         "weathersit": X_test["weathersit"].astype(int), "workingday": X_test["workingday"]})
    sandy = result.index.strftime("%Y-%m-%d").isin(SANDY)
    daily_error = (result["pred"] - result["cnt"]).abs().resample("D").mean()
    expected_hours = len(pd.date_range(raw.index.min(), raw.index.max(), freq="h"))

    def slice_scores(keys):
        return {
            str(k): {"hours": len(g), "mean_demand": float(g["cnt"].mean()),
                     **metrics(g["cnt"], g["pred"])}
            for k, g in result.groupby(keys)
        }

    summary = {
        "rows": {"raw": len(raw), "dev": len(dev), "test": len(test)},
        "period": [str(raw.index.min()), str(raw.index.max())],
        "missing_hours": expected_hours - len(raw),
        "mean_demand": {"dev": float(y_dev.mean()), "test": float(y_test.mean())},
        "selected": selected,
        "tuning": {"trials": trials, "best_params": params},
        "cv_mae": cv,
        "test": scores,
        "test_mae_vs_selected": gaps,
        "test_without_sandy": metrics(result.loc[~sandy, "cnt"], result.loc[~sandy, "pred"]),
        "intervals_90": {**intervals, "margin_log": interval.margin_},
        "ablation_cv_mae": ablation,
        "grouped_importance_mae": groups_importance,
        "by_month": slice_scores(months),
        "by_weather": slice_scores("weathersit"),
        "by_daytype": slice_scores("workingday"),
        "worst_days": {str(k.date()): float(v) for k, v in daily_error.nlargest(8).items()},
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    plots.daily_demand(raw, TEST_START, figures)
    plots.hourly_profile(raw, figures)
    plots.model_comparison(pd.Series({k: v["MAE"] for k, v in scores.items()}), selected, figures)
    plots.importance(pd.Series(groups_importance), figures)
    plots.error_heatmap(result, figures)
    full = result.reindex(pd.date_range(result.index.min(), result.index.max(), freq="h"))
    plots.forecast_window(full.loc["2012-10-08":"2012-10-14"], figures, "forecast_week",
                          "Forecast and actual rentals, one test week")
    plots.forecast_window(full.loc["2012-10-27":"2012-11-02"], figures, "forecast_sandy",
                          "Forecast and actual rentals around Hurricane Sandy")

    joblib.dump({"model": fitted[selected], "interval": interval}, model_dir / "model.joblib")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--quick", action="store_true", help="5 tuning trials instead of 40")
    args = parser.parse_args()
    summary = run(data.download(args.data_dir), args.out, args.model_dir, 5 if args.quick else 40)
    print(pd.DataFrame(summary["test"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
