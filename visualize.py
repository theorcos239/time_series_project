"""Рисунки из сохранённых результатов. Никаких заранее нарисованных побед."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from settings import ROOT

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})


def plot_run(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    try:
        relative = folder.resolve().relative_to(ROOT / "runs")
    except ValueError:
        relative = Path(config["profile"]) / folder.name
    out = ROOT / "visualizations" / relative
    out.mkdir(parents=True, exist_ok=True)
    title = f"{config['dataset']} · {config['mode']} · {config['model']['prior_params']['kernel']}"
    if config["profile"] != "paper":
        title += " · короткий запуск, не результат статьи"
    if (folder / "history.json").exists():
        history = pd.read_json(folder / "history.json")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        axes[0].plot(history.epoch, history.loss, marker=".")
        axes[0].set(xlabel="Эпоха", ylabel="MSE скорости", title="Обучение")
        val = history.dropna(subset=["val_CRPS9"])
        axes[1].plot(val.epoch, val.val_CRPS9, marker=".", color="tab:orange")
        axes[1].set(xlabel="Эпоха", ylabel="CRPS9 ↓", title="Validation")
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "learning.png")
        plt.close(fig)
    if (folder / "forecasts.npz").exists():
        data = np.load(folder / "forecasts.npz")
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), squeeze=False)
        for i, ax in enumerate(axes.flat):
            if i >= len(data["target"]):
                ax.set_visible(False)
                continue
            h, y, samples = data["history"][i], data["target"][i], data["samples"][i]
            y = np.where(data["observed"][i], y, np.nan)
            x = np.arange(len(y))
            lo, med, hi = np.quantile(samples, [.1, .5, .9], axis=0)
            ax.plot(np.arange(-len(h), 0), h, color="0.4", label="История")
            ax.plot(x, y, color="black", label="Факт")
            ax.plot(x, med, color="tab:blue", label="Медиана")
            ax.fill_between(x, lo, hi, color="tab:blue", alpha=.2, label="Интервал 10–90%")
            ax.axvline(-.5, color="0.5", linestyle="--")
            ax.set(xlabel="Шаг ряда от начала прогноза", title=f"Тестовое окно {i + 1}")
        axes.flat[0].legend(fontsize=8)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "forecasts.png")
        plt.close(fig)
    if (folder / "trajectory.npz").exists():
        data = np.load(folder / "trajectory.npz")
        path, context = data["path"][:, 0], int(data["context_length"])
        fig, ax = plt.subplots(figsize=(10, 4.5))
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "flow_blues", plt.get_cmap("Blues")(np.linspace(.25, .95, 256)))
        norm = matplotlib.colors.Normalize(vmin=0, vmax=1)
        for j, t in enumerate(np.linspace(0, 1, len(path))):
            label = "Начальная заготовка" if j == 0 else ("Итоговый сценарий" if j == len(path) - 1 else None)
            ax.plot(path[j, context:], color=cmap(norm(t)),
                    linewidth=2.2 if j in (0, len(path) - 1) else .85, label=label)
        ax.plot(data["target"][0], color="black", linewidth=2, linestyle="--", label="Факт", zorder=5)
        colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=.025)
        colorbar.set_label("Время генерации t: светлый → тёмный")
        colorbar.set_ticks([0, .25, .5, .75, 1])
        ax.set(xlabel="Шаг прогнозируемого ряда", ylabel="Значение", title=title)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "flow_path.png")
        plt.close(fig)
    if (folder / "steps.json").exists():
        data = pd.read_json(folder / "steps.json")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        axes[0].plot(data.steps, data.CRPS9, marker="o")
        axes[0].set(xlabel="Шаги Эйлера", ylabel="CRPS9 ↓")
        axes[1].plot(data.steps, data.seconds, marker="o", color="tab:orange")
        axes[1].set(xlabel="Шаги Эйлера", ylabel="Время оценки, с")
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "steps.png")
        plt.close(fig)
    if (folder / "prior_sampling.json").exists():
        data = pd.read_json(folder / "prior_sampling.json")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(data.prior_iterations, data.CRPS9, marker="o")
        ax.set(xlabel="Итерации prior sampling", ylabel="CRPS9 ↓", title=title)
        fig.tight_layout()
        fig.savefig(out / "prior_sampling.png")
        plt.close(fig)
    for path in folder.glob("generated_*.npz"):
        data = np.load(path)
        fig, axes = plt.subplots(2, 1, figsize=(10, 5))
        for ax, key in zip(axes, ["real", "generated"]):
            ax.plot(data[key][:4].T, alpha=.7)
            ax.set_title("Реальные нормированные окна" if key == "real" else "Синтетические окна")
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{path.stem}.png")
        plt.close(fig)
    print(f"Графики: {out}")


def summarize(root):
    rows = []
    for path in Path(root).rglob("results.json"):
        config = json.loads((path.parent / "config.json").read_text())
        result = json.loads(path.read_text())
        rows.append({"dataset": config["dataset"], "mode": config.get("baseline", config["mode"]),
                     "prior": "n/a" if "baseline" in config else config["model"]["prior_params"]["kernel"],
                     "profile": config["profile"], "seed": config["seed"],
                     "rollout_rounds": config.get("rollout_rounds", 0),
                     "lags": "n/a" if "baseline" in config else config["model"]["use_lags"],
                     "ema": "n/a" if "baseline" in config else config["model"]["use_ema"],
                     "bidirectional": "n/a" if "baseline" in config else config["model"]["backbone_params"].get("bidirectional", True),
                     "run": str(path.parent), **result["test"]})
    if not rows:
        raise ValueError("В папке ещё нет results.json")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "runs.csv", index=False)
    keys = ["profile", "dataset", "mode", "prior", "rollout_rounds", "lags", "ema", "bidirectional"]
    # Повторные запуски одного seed не являются независимыми повторениями.
    unique = frame.drop_duplicates(keys + ["seed"], keep="last")
    summary = unique.groupby(keys).CRPS9.agg(["mean", "std", "count"]).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    for (profile, dataset), group in summary.groupby(["profile", "dataset"]):
        labels = [f"{r['mode']} / {r['prior']}" +
                  (f" / rollout={r['rollout_rounds']}" if r['rollout_rounds'] else "") +
                  (" / no lags" if not r['lags'] else "") +
                  (" / no EMA" if not r['ema'] else "") +
                  (" / one direction" if not r['bidirectional'] else "")
                  for _, r in group.iterrows()]
        fig, ax = plt.subplots(figsize=(10, max(3, len(group) * .32)))
        ax.barh(np.arange(len(group)), group['mean'], xerr=group['std'].fillna(0), color="steelblue")
        ax.set_yticks(np.arange(len(group)), labels)
        ax.set(xlabel="CRPS9 ↓", title=f"{dataset} · {profile}" +
               (" · только проверка запуска" if profile == "smoke" else ""))
        fig.tight_layout()
        destination = ROOT / "visualizations" / profile
        destination.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination / f"comparison_{dataset}.png")
        plt.close(fig)
    from result_tables import build_tables
    build_tables(out / "summary.csv")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        print(summarize(args.folder).to_string(index=False))
    else:
        plot_run(args.folder)
