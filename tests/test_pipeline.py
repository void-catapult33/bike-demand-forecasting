from bikedemand.predict import forecast
from bikedemand.train import run


def test_full_run_writes_report_and_model(csv, tmp_path):
    summary = run(csv, tmp_path / "reports", tmp_path / "models", trials=1)
    best = summary["test"][summary["selected"]]["MAE"]
    assert best < summary["test"]["Seasonal naive"]["MAE"]
    assert (tmp_path / "reports/metrics.json").exists()
    assert len(list((tmp_path / "reports/figures").glob("*.png"))) == 7
    day = forecast("2012-11-14", csv, tmp_path / "models/model.joblib")
    assert (day["low"] <= day["high"]).all()
