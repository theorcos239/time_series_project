"""Базовые прогнозы на том же split. Настройки сохраняются рядом с метриками."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from gluonts.evaluation import Evaluator, make_evaluation_predictions
from gluonts.model.seasonal_naive import SeasonalNaivePredictor
from gluonts.time_feature import get_seasonality

from settings import ROOT, DATASETS, make_config
from model import ForecastModel
from data import load_data
from train import seed_everything, write_json

METHODS = ["seasonal", "deepar", "dlinear", "tft", "wavenet", "patchtst", "arima", "ets"]


def run(dataset, method, seed=6432, smoke=False, device="cpu"):
    profile = "smoke" if smoke else "paper"
    folder = ROOT / "runs" / profile / "baselines" / f"{dataset}_{method}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    # Две очереди могут дойти до одного baseline: обучение выполняется один раз.
    with FileLock(str(folder / "run.lock")):
        if (folder / "results.json").exists():
            print(f"Готово ранее: {folder.name}", flush=True)
            return json.loads((folder / "results.json").read_text())
        return _run(dataset, method, seed, smoke, device)


def _run(dataset, method, seed=6432, smoke=False, device="cpu"):
    seed_everything(seed)
    config = make_config(dataset, seed=seed, smoke=smoke, device=device)
    model = ForecastModel(config)
    train, val, test, metadata = load_data(config, model)
    horizon, freq = model.net.prediction_length, config["model"]["frequency"]
    folder = ROOT / "runs" / config["profile"] / "baselines" / f"{dataset}_{method}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "results.json").exists():
        raise FileExistsError(f"Результат уже существует: {folder}")
    write_json(folder / "config.json", {**config, "baseline": method})
    write_json(folder / "data.json", metadata)
    params = {}
    if method == "seasonal":
        predictor = SeasonalNaivePredictor(prediction_length=horizon, season_length=get_seasonality(freq))
    elif method in ["arima", "ets"]:
        try:
            from gluonts.ext.statsforecast import AutoARIMAPredictor, AutoETSPredictor
        except ImportError as exc:
            raise RuntimeError("Установи requirements-baselines.txt для ARIMA/ETS") from exc
        cls = AutoARIMAPredictor if method == "arima" else AutoETSPredictor
        params = {"season_length": get_seasonality(freq), "quantile_levels": list(np.arange(.1, 1, .1))}
        predictor = cls(prediction_length=horizon, **params)
        if smoke and method == "arima":
            # Smoke проверяет весь pipeline, а не многоминутный поиск на годах
            # истории. Последние test targets и дата прогноза сохраняются.
            fit_length = max(8 * get_seasonality(freq), 4 * horizon)
            shortened = []
            for entry in test:
                cut = max(0, len(entry["target"]) - fit_length - horizon)
                shortened.append({**entry, "target": entry["target"][cut:],
                                  "start": entry["start"] + cut})
            test = shortened
            write_json(folder / "smoke_budget.json", {"fit_history": fit_length,
                        "test_targets_unchanged": True, "applies_to": "ARIMA smoke only"})
    else:
        from gluonts.torch.model.deepar import DeepAREstimator
        from gluonts.torch.model.d_linear import DLinearEstimator
        from gluonts.torch.model.tft import TemporalFusionTransformerEstimator
        from gluonts.torch.model.wavenet import WaveNetEstimator
        from gluonts.torch.model.patch_tst import PatchTSTEstimator
        classes = {"deepar": DeepAREstimator, "dlinear": DLinearEstimator,
                   "tft": TemporalFusionTransformerEstimator, "wavenet": WaveNetEstimator,
                   "patchtst": PatchTSTEstimator}
        params = {"prediction_length": horizon,
                  "batch_size": 2 if smoke else 32, "num_batches_per_epoch": 2 if smoke else 50,
                  "trainer_kwargs": {"max_epochs": 1 if smoke else 100,
                                     "accelerator": "gpu" if device.startswith("cuda") else "cpu",
                                     "devices": [int(device.split(":")[-1])] if device.startswith("cuda:") else 1,
                                     "default_root_dir": str(folder), "enable_progress_bar": False}}
        if method in ["deepar", "tft", "wavenet"]:
            params["freq"] = freq
        if method == "patchtst":
            params.update(patch_len=16, context_length=max(32, horizon))
        estimator = classes[method](**params)
        predictor = estimator.train(train, validation_data=val)
        (folder / "predictor").mkdir(exist_ok=True)
        predictor.serialize(folder / "predictor")
    write_json(folder / "estimator_params.json", params)
    forecasts, targets = make_evaluation_predictions(test, predictor, num_samples=config["evaluation"]["samples"])
    forecasts, targets = list(forecasts), list(targets)
    metrics, per_series = Evaluator(num_workers=0)(targets, forecasts)
    result = {"CRPS9": float(metrics["mean_wQuantileLoss"]), "ND": float(metrics["ND"]),
              "NRMSE": float(metrics["NRMSE"])}
    write_json(folder / "results.json", {"test": result, "baseline": method,
                                         "profile": config["profile"]})
    per_series.to_csv(folder / "per_series.csv", index=False)
    print(method, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, default="electricity")
    p.add_argument("--method", choices=METHODS, default="seasonal")
    p.add_argument("--seed", type=int, default=6432)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(**vars(args))
