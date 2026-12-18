import numpy as np
import pandas as pd
import pytest
from gluonts.evaluation import Evaluator
from gluonts.model.forecast import SampleForecast

from metrics import forecast_metrics, wasserstein2


def test_metrics_agree_with_gluonts():
    rng = np.random.default_rng(42)
    y = rng.uniform(1, 5, (3, 5))
    samples = rng.uniform(0, 7, (3, 100, 5))
    start = pd.Period("2024-01-01", freq="h")
    forecasts = [SampleForecast(s, start) for s in samples]
    targets = [pd.Series(row, index=pd.period_range(start, periods=5)) for row in y]
    reference, _ = Evaluator(num_workers=0)(targets, forecasts)
    actual = forecast_metrics(y, samples)
    assert actual["CRPS9"] == pytest.approx(reference["mean_wQuantileLoss"])
    assert actual["ND"] == pytest.approx(reference["ND"])
    assert actual["NRMSE"] == pytest.approx(reference["NRMSE"])


def test_perfect_forecast_and_missing_observations():
    y = np.array([[1., 2., np.nan]])
    samples = np.array([[[1., 2., 50.], [1., 2., 100.]]])
    actual = forecast_metrics(y, samples)
    assert actual["CRPS"] == 0
    assert actual["CRPS9"] == 0
    assert actual["coverage80"] == 1


def test_wasserstein_known_translation():
    assert wasserstein2(np.zeros((3, 2)), np.ones((3, 2))) == pytest.approx(2**0.5)
