"""Обучение одного варианта TSFlow и оценка на настоящем test split."""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from settings import ROOT, DATASETS, PRIORS, AUTHOR_COMMIT, make_config
from model import ForecastModel
from data import load_data, train_loader, evaluation_batches, to_device, checkpoint_validation
from metrics import forecast_metrics, wasserstein2


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def evaluate(model, data, config, samples=None, steps=None, guidance=None, save=None):
    samples = samples or config["evaluation"]["samples"]
    steps = steps if steps is not None else config["model"]["num_steps"]
    targets, forecasts, observed, histories = [], [], [], []
    start = time.perf_counter()
    for batch in evaluation_batches(data, model, config["evaluation"]["batch_size"]):
        forecasts.append(model.predict(batch, samples, steps, guidance))
        targets.append(batch["future_target"].cpu().numpy())
        observed.append(batch["future_observed_values"].cpu().numpy())
        histories.append(batch["past_target"][:, -model.net.context_length:].cpu().numpy())
    y, draws, mask = map(np.concatenate, (targets, forecasts, observed))
    result = forecast_metrics(y, draws, mask)
    result.update(seconds=time.perf_counter() - start, windows=len(y), samples=samples, steps=steps)
    if save:
        np.savez_compressed(save, history=np.concatenate(histories)[:4],
                            target=y[:4], samples=draws[:4], observed=mask[:4])
    return result


def train(config, folder, resume=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        if old != config:
            raise ValueError("В папке уже другой конфиг. Выбери новую папку результатов")
        if not resume:
            raise FileExistsError("Папка запуска уже существует. Используй --resume или другой --out")
    write_json(config_path, config)
    write_json(folder / "environment.json", {
        "author_commit": AUTHOR_COMMIT, "torch": torch.__version__,
        "device": config["device"], "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_cpu_fallback": __import__("os").environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
        "s4_kernel_and_fft_device": "cpu" if config["device"] == "mps" else config["device"],
        "packages": subprocess.check_output(
            [sys.executable,
             "-c", "import importlib.metadata as m; print('\\n'.join(sorted(d.metadata['Name']+'=='+d.version for d in m.distributions())))"],
            text=True).splitlines(),
    })
    seed_everything(config["seed"])
    model = ForecastModel(config)
    train_data, val_data, test_data, metadata = load_data(config, model)
    write_json(folder / "data.json", metadata)
    optimizer = model.net.configure_optimizers()[0]
    epoch0, best, history = 0, float("inf"), []
    stale = 0
    last_path = folder / "last.pt"
    if resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        model.net.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        epoch0, best, history = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["history"]
        stale = checkpoint.get("stale", 0)
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        if checkpoint.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        if checkpoint.get("mps_rng") is not None and config["device"] == "mps":
            torch.mps.set_rng_state(checkpoint["mps_rng"].cpu())
    loader = train_loader(train_data, config, model)
    params = config["training"]
    selection_data = checkpoint_validation(val_data, config)
    if config.get("validation_artifacts"):
        write_json(folder / "validation_selection.json", {
            "available_windows": len(val_data), "selection_windows": len(selection_data),
            "selection": "equally spaced indices, fixed before training",
            "indices": np.linspace(0, len(val_data) - 1, len(selection_data), dtype=int).tolist(),
            "final_test_limit": config["evaluation"]["limit"]})
    for epoch in range(epoch0, params["epochs"]):
        if params.get("patience") and stale >= params["patience"] and epoch >= params.get("min_epochs", 0):
            break
        model.net.train()
        start = time.perf_counter()
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(to_device(batch, model.net.device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Нечисловой loss на эпохе {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.net.parameters(), params["clip"], error_if_nonfinite=True)
            optimizer.step()
            if model.net.use_ema:
                model.net.ema_backbone.update()
            losses.append(loss.item())
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)),
               "train_seconds": time.perf_counter() - start,
               "optimizer_steps": (epoch + 1) * params["batches"]}
        if (epoch + 1) % params["val_every"] == 0 or epoch + 1 == params["epochs"]:
            seed_everything(config["seed"] + 100000)
            metrics = evaluate(model, selection_data, config, samples=config["evaluation"]["val_samples"])
            row["val_CRPS9"] = metrics["CRPS9"]
            old_best = best
            if metrics["CRPS9"] < best:
                best = metrics["CRPS9"]
                torch.save(model.net.state_dict(), folder / "best.pt")
            stale = 0 if metrics["CRPS9"] < old_best - params.get("min_delta", 0) else stale + 1
            if config.get("validation_artifacts"):
                save_validation_artifacts(model, selection_data, config, folder, epoch + 1)
            seed_everything(config["seed"] + epoch + 1)
        history.append(row)
        write_json(folder / "history.json", history)
        torch.save({"epoch": epoch, "state_dict": model.net.state_dict(),
                    "optimizer": optimizer.state_dict(), "best": best, "history": history, "stale": stale,
                    "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                    "python_rng": random.getstate(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "mps_rng": torch.mps.get_rng_state() if config["device"] == "mps" else None},
                   last_path)
        if config.get("validation_artifacts"):
            write_json(folder / "progress.json", {**row, "stage": "training",
                       "max_epochs": params["epochs"], "stale_checks": stale})
        print(json.dumps(row), flush=True)

    model.net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    if config.get("validation_artifacts"):
        best_epoch = min((r for r in history if "val_CRPS9" in r), key=lambda r: r["val_CRPS9"])["epoch"]
        save_validation_artifacts(model, selection_data, config, folder, best_epoch, final=True)
        write_json(folder / "progress.json", {"stage": "test", "epochs_completed": len(history),
                   "best_epoch": best_epoch, "early_stopped": len(history) < params["epochs"]})
    guidance = None
    if not model.conditional:
        scores = []
        for scale in config["guidance_grid"]:
            seed_everything(config["seed"] + 100000)
            score = evaluate(model, val_data, config, samples=config["evaluation"]["val_samples"], guidance=scale)
            scores.append({"guidance": scale, **score})
        guidance = min(scores, key=lambda x: x["CRPS9"])["guidance"]
        write_json(folder / "guidance_validation.json", scores)
    seed_everything(config["seed"] + 200000)
    metrics = evaluate(model, test_data, config, guidance=guidance, save=folder / "forecasts.npz")
    write_json(folder / "results.json", {"profile": config["profile"], "test": metrics,
                                        "best_validation_CRPS9": best, "guidance": guidance})
    if model.conditional:
        batch = next(evaluation_batches(test_data[:1], model, 1))
        path = model.trajectory(batch, steps=config["model"]["num_steps"])
        np.savez_compressed(folder / "trajectory.npz", path=path,
                            target=batch["future_target"].cpu().numpy(),
                            context_length=model.net.context_length)
    if config.get("validation_artifacts"):
        from comparison_plots import plot_test_forecast
        plot_test_forecast(folder)
        write_json(folder / "progress.json", {"stage": "complete", "epochs_completed": len(history),
                   "best_epoch": best_epoch, "early_stopped": len(history) < params["epochs"]})
    print("Test:", metrics, flush=True)
    return model, (train_data, val_data, test_data)


def save_validation_artifacts(model, data, config, folder, epoch, final=False):
    """Одни и те же четыре validation-окна и GP noise seed для обеих моделей."""
    destination = folder / "validation" / ("best" if final else f"epoch_{epoch:03d}")
    destination.mkdir(parents=True, exist_ok=True)
    seed_everything(config["seed"] + 500000)
    evaluate(model, data[:4], config, samples=32, save=destination / "forecasts.npz")
    seed_everything(config["seed"] + 600000)
    batch = next(evaluation_batches(data[:4], model, 4))
    path = model.trajectory(batch, steps=config["model"]["num_steps"])
    np.savez_compressed(destination / "trajectory.npz", path=path,
                        target=batch["future_target"].cpu().numpy(),
                        context_length=model.net.context_length,
                        observed=batch["future_observed_values"].cpu().numpy())
    write_json(destination / "metadata.json", {"split": "validation", "epoch": epoch,
               "rollout_rounds": config["rollout_rounds"], "fixed_history": config["fixed_history"]})
    from comparison_plots import plot_validation
    plot_validation(destination, config)


def load_run(folder, device="cpu"):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    config["device"] = device
    model = ForecastModel(config)
    model.net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    return config, model, load_data(config, model)


def generation_experiment(folder, device="cpu", count=None, steps=(4, 16)):
    """Таблицы 1 и 2: W2 и linear predictive score из синтетических окон."""
    from sklearn.linear_model import Ridge
    config, model, (train_data, _, test_data, _) = load_run(folder, device)
    if model.conditional:
        raise ValueError("Нужен запуск --mode unconditional")
    count = count or config["evaluation"]["generation_samples"]
    context, horizon = model.net.context_length, model.net.prediction_length
    seed_everything(config["seed"] + 300000)
    real = []
    loader = train_loader(train_data, config, model)
    while sum(len(x) for x in real) < count:
        for batch in loader:
            values, _, _ = model.net._extract_features(to_device(batch, device))
            real.append(values.squeeze(-1).cpu().numpy())
            if sum(len(x) for x in real) >= count:
                break
    real = np.concatenate(real)[:count]
    rows = []
    for nsteps in steps:
        seed_everything(config["seed"] + 400000)
        generated = model.generate(count, nsteps, config["training"]["batch_size"])
        w2 = wasserstein2(real, generated)
        # Исходный LinearEstimator не опубликован. Явно фиксируем восстановленный Ridge.
        ridge = Ridge(alpha=1.0).fit(generated[:, :context], generated[:, context:])
        ys, predictions, masks = [], [], []
        for batch in evaluation_batches(test_data, model, config["evaluation"]["batch_size"]):
            scale = batch["mean"].cpu().numpy()
            past = batch["past_target"][:, -context:].cpu().numpy() / scale
            predictions.append((ridge.predict(past) * scale)[:, None, :])
            ys.append(batch["future_target"].cpu().numpy())
            masks.append(batch["future_observed_values"].cpu().numpy())
        lps = forecast_metrics(np.concatenate(ys), np.concatenate(predictions), np.concatenate(masks))["CRPS9"]
        rows.append({"steps": nsteps, "samples": count, "W2": w2, "LPS_ridge1": lps})
        np.savez_compressed(Path(folder) / f"generated_{nsteps}.npz", real=real[:16], generated=generated[:16])
    write_json(Path(folder) / "generation.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="electricity")
    parser.add_argument("--mode", choices=["conditional", "unconditional"], default="conditional")
    parser.add_argument("--prior", choices=PRIORS, default="ou")
    parser.add_argument("--seed", type=int, default=6432)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text()) if args.config else make_config(
        args.dataset, args.mode, args.prior, args.seed, args.smoke, args.device)
    folder = args.out or ROOT / "runs" / config["profile"] / f"{config['dataset']}_{config['mode']}_{config['model']['prior_params']['kernel']}_{config['seed']}"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "run.lock")):
        if args.resume and (folder / "results.json").exists():
            if json.loads((folder / "config.json").read_text()) != config:
                raise ValueError("В папке уже другой конфиг")
            print(f"Готово ранее: {folder}")
            return
        train(config, folder, args.resume)
        from visualize import plot_run
        plot_run(folder)


if __name__ == "__main__":
    main()
