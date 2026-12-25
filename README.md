# Bike demand forecasting

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Forecasts how many bikes will be rented in Washington, D.C. each hour, 24 hours ahead, using two
years of free data from the [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset).

On four months of data the model never trained on, it is off by **38.4 rentals per hour** on
average, against **70.0** for repeating last week. That is 45% less error, where an average hour
has 240 rentals.

These scores use the weather that actually happened. A live system would only have a weather
forecast, so expect it to do worse.

![Forecast and actual rentals over one test week](reports/figures/forecast_week.png)

## Results

Models were chosen by cross-validation on data before September 2012, then scored on September to
December 2012.

| Model | Cross-validation MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Seasonal naive (same hour last week) | 56.7 | 70.0 | 119.6 | 0.698 |
| Ridge regression, log target | 46.2 | 46.7 | 72.3 | 0.890 |
| Random forest | 45.0 | 46.6 | 75.8 | 0.879 |
| Poisson regression | 44.4 | 41.6 | 65.7 | 0.909 |
| Gradient boosting, Poisson loss | 47.1 | 37.8 | 59.4 | 0.926 |
| Gradient boosting, level-relative | 41.3 | 39.6 | 61.5 | 0.920 |
| **Gradient boosting, level-relative, tuned (selected)** | **37.6** | **38.4** | **60.6** | **0.922** |

MAE is the mean absolute error in rentals per hour.

- **The selected model did not have the lowest test error.** Boosting with Poisson loss beat it by
  0.6 rentals per hour. The 95% interval on that gap runs from 2.4 better to 1.3 worse, so the test
  period cannot separate them. The selection stands because switching after seeing the test scores
  would make them meaningless as a test.
- **Tuning helped less than it seemed to.** It cut cross-validation error by 3.7, but test error by
  only 1.2, with an interval that includes zero.
- **A plain Poisson regression comes close**, 3.2 behind the selected model.

All metrics are in [`reports/metrics.json`](reports/metrics.json).

## The data

17,379 hourly rows from January 2011 to December 2012, with weather and calendar columns. Demand
grew quickly, and working days look nothing like weekends.

![Rentals per day](reports/figures/daily_demand.png)
![Average rentals by hour of day](reports/figures/hourly_profile.png)

## How it works

**No peeking.** A forecast for an hour only uses rentals from at least 24 hours before it. A test
changes later rentals and checks that the features stay the same. The dataset's `casual` and
`registered` columns add up to the target, so they are never used as inputs.

**Missing hours.** 165 hours have no row, and the file has no hours with zero rentals. Past-demand
features treat the missing hours as zero, so "24 hours ago" always means 24 hours on the clock.

**Handling growth.** Decision trees cannot predict above the range they were trained on, which is a
problem when demand is growing. The level-relative models predict demand compared with the past
week's average, then scale back up.

**Validation in time order.** Four two-month folds in 2012 each train only on earlier data. The 40
tuning trials use the same folds. Gaps between models get intervals by resampling whole weeks,
because errors in neighbouring hours are related.

**Prediction intervals.** Two quantile models give a range, and conformal calibration on July and
August 2012 widens it.

## What drives the forecast

![Rise in error when each feature group is shuffled](reports/figures/feature_importance.png)

Past demand matters most. Its bar is inflated, though: the group includes the weekly average that
sets the forecast's scale, so shuffling it breaks that too.

Retraining without each group is a fairer check:

| Features used | Cross-validation MAE |
|---|---:|
| All | 37.6 |
| Without season | 38.4 |
| Without past demand, except the weekly average | 46.2 |
| Without weather or season | 49.3 |
| Without weather | 66.6 |

Removing weather alone is worse than removing weather and season together. With under two years of
data, most dates have been seen only once. Without weather to explain a rainy day, the model
blames the date, and the same date a year later gets a bad forecast.

## Where it falls short

![Error by weekday and hour](reports/figures/error_heatmap.png)

- **Holidays.** Four of the eight worst test days are 21 to 24 November 2012, around Thanksgiving.
  The only holiday input is a flag for the day itself.
- **Rain and snow.** Error is 42% of demand in light rain or snow, against 14% in clear weather.
- **The 90% intervals are too narrow.** They contain the actual value 86% of the time, and 78% in
  November. Before calibration it was 78% overall. Calibrating on summer does not fully carry over
  to autumn.
- **Hurricane Sandy.** The service has no data for most of 29 and 30 October 2012. When rentals
  restarted, the model expected far more than there were.
  ([chart](reports/figures/forecast_sandy.png))
- **One city, two years.** The test covers only autumn and early winter, and the data ends in 2012.

Useful next steps would be real weather forecasts as inputs, features for days near holidays, and
recalibrating the intervals every week.

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m bikedemand.train               # downloads the data; about 5 minutes on 4 cores
python -m bikedemand.predict 2012-11-14  # forecast against actual for one day
pytest                                   # uses made-up data, no download
```

`python -m bikedemand.train --quick` tries 5 tuning settings instead of 40, so its results will
differ. Training rewrites `reports/`.

| Path | Contents |
|---|---|
| `src/bikedemand/data.py` | Download, load and validate |
| `src/bikedemand/features.py` | Features and the 24-hour rule |
| `src/bikedemand/models.py` | Models and prediction intervals |
| `src/bikedemand/evaluate.py` | Time splits, metrics, bootstrap, importance |
| `src/bikedemand/train.py` | The full experiment |
| `src/bikedemand/predict.py` | Forecast for one day |

## Data credit and licence

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is downloaded when you run the
project and is not stored in this repository.

The code is under the [MIT licence](LICENSE).
