from types import SimpleNamespace

import numpy as np
import pandas as pd

import data
from model import ForecastModel
from settings import make_config


def test_validation_and_test_never_enter_train_scale(monkeypatch):
    # Последнее окно train становится validation. Его экстремальные значения
    # не должны влиять ни на train, ни на scale для последующей оценки.
    history = np.ones(900, dtype=np.float32)
    validation = np.full(24, 1000, dtype=np.float32)
    future = np.full(24, 1e6, dtype=np.float32)
    entry = {"target": np.r_[history, validation], "item_id": "0",
             "start": pd.Period("2020-01-01", freq="h")}
    test = {**entry, "target": np.r_[history, validation, future]}
    dataset = SimpleNamespace(train=[entry], test=[test],
                              metadata=SimpleNamespace(freq="H", prediction_length=24))
    monkeypatch.setattr(data, "get_dataset", lambda *a, **k: dataset)
    config = make_config(smoke=True)
    train, val, test, _ = data.load_data(config, ForecastModel(config))
    np.testing.assert_array_equal(train[0]["target"], history)
    for collection in [train, val, test]:
        assert collection[0]["mean"].item() == 1
    np.testing.assert_array_equal(val[0]["target"][-24:], validation)
    np.testing.assert_array_equal(test[0]["target"][-24:], future)


def test_smoke_selects_same_series_without_lags(monkeypatch):
    entries = [{"target": np.ones(length, dtype=np.float32), "item_id": str(i),
                "start": pd.Period("2020-01-01", freq="h")}
               for i, length in enumerate([500, 950, 1000])]
    test = [{**entry, "target": np.r_[entry["target"], np.ones(24)]} for entry in entries]
    dataset = SimpleNamespace(train=entries, test=test,
                              metadata=SimpleNamespace(freq="H", prediction_length=24))
    monkeypatch.setattr(data, "get_dataset", lambda *a, **k: dataset)
    config = make_config(smoke=True)
    config["train_series_limit"] = 2
    _, _, _, base = data.load_data(config, ForecastModel(config))
    config["model"]["use_lags"] = False
    _, _, _, ablation = data.load_data(config, ForecastModel(config))
    assert base["train_ids"] == ablation["train_ids"] == ["1", "2"]
    assert base["test_ids"] == ablation["test_ids"]
