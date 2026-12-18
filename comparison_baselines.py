"""Бейзлайны нового сравнения: тот же split, максимум 240 прошлых значений."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from gluonts.evaluation import Evaluator, make_evaluation_predictions
from gluonts.time_feature import get_seasonality
from gluonts.model.seasonal_naive import SeasonalNaivePredictor
from gluonts.transform import ExpectedNumInstanceSampler

from data import load_data, checkpoint_validation, restrict_history
from model import ForecastModel
from train import seed_everything, write_json


def run_baseline(config, method, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    saved_config = {**config, "baseline": method}
    with FileLock(str(folder / "run.lock")):
        if (folder / "config.json").exists():
            if json.loads((folder / "config.json").read_text()) != saved_config:
                raise ValueError(f"Другой конфиг: {folder}")
        if (folder / "results.json").exists():
            return
        write_json(folder / "config.json", saved_config)
        seed_everything(config["seed"])
        # Загрузка split не требует размещения S4-сети на GPU.
        cpu_config = {**config, "device": "cpu"}
        holder = ForecastModel(cpu_config)
        train, val, test, metadata = load_data(config, holder)
        del holder
        write_json(folder / "data.json", metadata)
        length, horizon = config["fixed_history"], config["model"]["prediction_length"]
        freq, device = config["model"]["frequency"], config["device"]
        params = {}
        started = time.perf_counter()
        neural = method not in ["seasonal", "arima", "ets"]
        write_json(folder / "progress.json", {"stage": "training" if neural else "test",
                   "device": device if neural else "cpu", "method": method})
        if not neural:
            test = restrict_history(test, length, horizon)
            if method == "seasonal":
                predictor = SeasonalNaivePredictor(prediction_length=horizon, season_length=get_seasonality(freq))
            else:
                from gluonts.ext.statsforecast import AutoARIMAPredictor, AutoETSPredictor
                cls = AutoARIMAPredictor if method == "arima" else AutoETSPredictor
                params = {"season_length": get_seasonality(freq), "quantile_levels": list(np.arange(.1, 1, .1))}
                predictor = cls(prediction_length=horizon, **params)
            effective_history = length
        else:
            from lightning.pytorch.callbacks import EarlyStopping, Callback
            from gluonts.torch.model.deepar import DeepAREstimator
            from gluonts.torch.model.d_linear import DLinearEstimator
            from gluonts.torch.model.tft import TemporalFusionTransformerEstimator
            from gluonts.torch.model.wavenet import WaveNetEstimator
            from gluonts.torch.model.patch_tst import PatchTSTEstimator
            from gluonts.model.predictor import Predictor
            classes = {"deepar": DeepAREstimator, "dlinear": DLinearEstimator,
                       "tft": TemporalFusionTransformerEstimator, "wavenet": WaveNetEstimator,
                       "patchtst": PatchTSTEstimator}

            class Progress(Callback):
                def on_fit_start(self, trainer, module):
                    if device == "mps" and method == "wavenet":
                        from mps_support import contiguous_conv_gradients
                        contiguous_conv_gradients(module)

                def on_validation_end(self, trainer, module):
                    if trainer.sanity_checking:
                        return
                    value = trainer.callback_metrics.get("val_loss")
                    write_json(folder / "progress.json", {"stage": "training", "device": device,
                               "epoch": trainer.current_epoch + 1, "max_epochs": config["training"]["epochs"],
                               "validation_loss": float(value) if value is not None else None})

            params = {"prediction_length": horizon, "batch_size": config["training"]["batch_size"],
                      "num_batches_per_epoch": config["training"]["batches"],
                      "train_sampler": ExpectedNumInstanceSampler(num_instances=1, min_past=length, min_future=horizon),
                      "trainer_kwargs": {"max_epochs": config["training"]["epochs"],
                                         "min_epochs": config["training"]["min_epochs"],
                                         "accelerator": "mps" if device == "mps" else "gpu" if device.startswith("cuda") else "cpu",
                                         "devices": 1, "default_root_dir": str(folder), "enable_progress_bar": False,
                                         "gradient_clip_val": .5,
                                         "callbacks": [EarlyStopping(monitor="val_loss", patience=config["training"]["patience"],
                                                                     min_delta=config["training"]["min_delta"], mode="min"), Progress()]}}
            if method in ["deepar", "tft", "wavenet"]:
                params["freq"] = freq
            if method == "deepar":
                # DeepAR получает context + max(lags) прошлых target-значений.
                params.update(context_length=length - 1, lags_seq=[1])
            elif method == "wavenet":
                # У WaveNet дискретный размер рецептивного поля: 128 ≤ 240.
                params.update(dilation_depth=7)
            else:
                params["context_length"] = length
            if method == "patchtst":
                params["patch_len"] = 16
            effective_history = 128 if method == "wavenet" else length
            if (folder / "predictor/predictor.json").exists():
                predictor = Predictor.deserialize(folder / "predictor", device=torch.device(device))
            else:
                estimator = classes[method](**params)
                predictor = estimator.train(train, validation_data=checkpoint_validation(val, config))
                (folder / "predictor").mkdir(exist_ok=True)
                predictor.serialize(folder / "predictor")
            # GluonTS восстанавливает best checkpoint на CPU; инференс также переносим на GPU.
            predictor.prediction_net.to(torch.device(device))
            predictor.device = torch.device(device)
        write_json(folder / "settings.json", {"history_budget": length, "effective_target_history": effective_history,
                   "normalization": "local past only", "device": device if neural else "cpu",
                   "max_epochs": config["training"]["epochs"] if neural else None,
                   "batch_size": config["training"]["batch_size"] if neural else None,
                   "train_batches_per_epoch": config["training"]["batches"] if neural else None,
                   "validation_selection_windows": len(checkpoint_validation(val, config))})
        write_json(folder / "progress.json", {"stage": "test", "device": device if neural else "cpu"})
        seed_everything(config["seed"] + 200000)
        forecasts, targets = make_evaluation_predictions(test, predictor, num_samples=config["evaluation"]["samples"])
        prediction_started = time.perf_counter()
        completed_forecasts = []
        write_json(folder / "progress.json", {
            "stage": "test", "device": device if neural else "cpu",
            "completed_windows": 0, "total_windows": len(test),
            "prediction_seconds": 0.0,
        })
        for forecast in forecasts:
            completed_forecasts.append(forecast)
            count = len(completed_forecasts)
            elapsed = time.perf_counter() - prediction_started
            write_json(folder / "progress.json", {
                "stage": "test", "device": device if neural else "cpu",
                "completed_windows": count, "total_windows": len(test),
                "prediction_seconds": elapsed,
                "last_window_completed_unix": time.time(),
            })
            if count == 1 or count % 10 == 0 or count == len(test):
                print(f"{method}: test {count}/{len(test)} windows, {elapsed:.1f}s", flush=True)
        forecasts, targets = completed_forecasts, list(targets)
        metrics, per_series = Evaluator(num_workers=0)(targets, forecasts)
        result = {"CRPS9": float(metrics["mean_wQuantileLoss"]), "ND": float(metrics["ND"]),
                  "NRMSE": float(metrics["NRMSE"]), "windows": len(targets),
                  "total_seconds": time.perf_counter() - started}
        np.savez_compressed(folder / "forecasts.npz",
                            history=np.stack([e["target"][-horizon-length:-horizon] for e in test[:4]]),
                            target=np.stack([e["target"][-horizon:] for e in test[:4]]),
                            lower=np.stack([f.quantile(.1) for f in forecasts[:4]]),
                            median=np.stack([f.quantile(.5) for f in forecasts[:4]]),
                            upper=np.stack([f.quantile(.9) for f in forecasts[:4]]))
        per_series.to_csv(folder / "per_series.csv", index=False)
        write_json(folder / "results.json", {"test": result, "baseline": method, "profile": config["profile"]})
        write_json(folder / "progress.json", {"stage": "complete", "device": device if neural else "cpu"})
        print(method, result, flush=True)
