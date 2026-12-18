"""Validation-пути генерации и итоговые TEST-сравнения нового эксперимента."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from settings import ROOT, DATASETS

LABELS = {"tsflow": "TSFlow", "tsflow_rollout3": "TSFlow + 3 поправки",
          "seasonal": "Seasonal naive", "arima": "AutoARIMA", "ets": "AutoETS",
          "deepar": "DeepAR", "dlinear": "DLinear", "tft": "TFT",
          "wavenet": "WaveNet", "patchtst": "PatchTST"}


def output_dir(folder):
    out = ROOT / "visualizations" / Path(folder).resolve().relative_to(ROOT / "runs")
    out.mkdir(parents=True, exist_ok=True)
    return out


def forecast_panel(ax, data, i=0, title=""):
    y = data["target"][i]
    h = data["history"][i][-2 * len(y):]
    if "samples" in data:
        lo, med, hi = np.quantile(data["samples"][i], [.1, .5, .9], axis=0)
    else:
        lo, med, hi = data["lower"][i], data["median"][i], data["upper"][i]
    if "observed" in data:
        y = np.where(data["observed"][i], y, np.nan)
    ax.plot(np.arange(-len(h), 0), h, color=".55", label="История (фрагмент)")
    ax.plot(y, color="black", label="Факт")
    ax.plot(med, color="#2477a8", label="Медиана")
    ax.fill_between(np.arange(len(y)), lo, hi, color="#2477a8", alpha=.2, label="10–90%")
    ax.axvline(-.5, color=".6", linestyle="--")
    ax.set(title=title, xlabel="Шаг относительно начала прогноза")
    ax.grid(alpha=.15)


def plot_validation(folder, config):
    folder = Path(folder)
    out = output_dir(folder)
    data = np.load(folder / "trajectory.npz")
    paths, context = data["path"], int(data["context_length"])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "flow", plt.get_cmap("Blues")(np.linspace(.25, .95, 256)))
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for i, ax in enumerate(axes.flat):
        if i >= paths.shape[1]:
            ax.set_visible(False)
            continue
        for j, t in enumerate(np.linspace(0, 1, len(paths))):
            ax.plot(paths[j, i, context:], color=cmap(t), linewidth=1 if j < len(paths)-1 else 2)
        ax.plot(np.where(data["observed"][i], data["target"][i], np.nan), "k--", label="Факт")
        ax.set(title=f"Validation-окно {i+1}", xlabel="Шаг прогноза")
        ax.legend()
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=cmap),
                 ax=list(axes.flat), label="Время генерации t: светлый → тёмный", shrink=.8)
    fig.suptitle(f"{config['dataset']} · поправок: {config['rollout_rounds']} · {folder.name} · VALIDATION")
    fig.savefig(out / "flow_path.png", dpi=140)
    plt.close(fig)
    forecast = np.load(folder / "forecasts.npz")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for i, ax in enumerate(axes.flat):
        if i < len(forecast["target"]):
            forecast_panel(ax, forecast, i, f"Validation-окно {i+1}")
        else:
            ax.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"{config['dataset']} · поправок: {config['rollout_rounds']} · {folder.name} · VALIDATION")
    fig.savefig(out / "forecasts.png", dpi=140)
    plt.close(fig)


def plot_test_forecast(folder):
    folder = Path(folder)
    data = np.load(folder / "forecasts.npz")
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    forecast_panel(ax, data, title=f"{folder.parent.name} · {LABELS.get(folder.name, folder.name)} · TEST")
    ax.legend(fontsize=9)
    fig.savefig(output_dir(folder) / "test_forecast.png", dpi=150)
    plt.close(fig)


def build_report(root=None):
    root = Path(root or ROOT / "runs/comparison")
    rows = []
    for dataset in DATASETS:
        for method in LABELS:
            path = root / dataset / method / "results.json"
            if path.exists():
                result = json.loads(path.read_text())
                rows.append({"dataset": dataset, "model": method, **result["test"]})
    if not rows:
        return
    result_dir = ROOT / "results/comparison"
    result_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(result_dir / "test_metrics.csv", index=False)
    table = frame.pivot(index="model", columns="dataset", values="CRPS9").reindex(
        index=list(LABELS), columns=list(DATASETS))
    table.rename(index=LABELS).to_csv(result_dir / "test_table.csv")
    destination = ROOT / "visualizations/comparison"
    destination.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 7), constrained_layout=True)
    masked = np.ma.masked_invalid(table.rank(axis=0, pct=True).to_numpy())
    cmap = plt.get_cmap("YlGn_r").copy()
    cmap.set_bad("#eeeeee")
    ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(DATASETS)), list(DATASETS))
    ax.set_yticks(range(len(LABELS)), list(LABELS.values()))
    for i in range(len(table)):
        for j in range(len(table.columns)):
            value = table.iloc[i, j]
            ax.text(j, i, f"{value:.3f}" if np.isfinite(value) else "…", ha="center", va="center",
                    weight="bold" if value == table.iloc[:, j].min() else "normal")
    ax.set_title(f"TEST · CRPS9 ↓ · история ≤240 · готово {len(rows)}/80\n"
                 "Цвет — место внутри датасета; пропуски означают незавершённое обучение")
    fig.savefig(destination / "test_table.png", dpi=160)
    fig.savefig(destination / "test_table.pdf")
    plt.close(fig)
    for dataset, group in frame.groupby("dataset"):
        fig, axes = plt.subplots(3, 1, figsize=(12, 12), constrained_layout=True)
        ordered = group.sort_values("CRPS9")
        axes[0].barh([LABELS[k] for k in ordered.model], ordered.CRPS9, color="#5a96af")
        axes[0].invert_yaxis()
        axes[0].set(xlabel="CRPS9 ↓ на всех доступных test-окнах", title="Сравнение с бейзлайнами")
        for ax, method in zip(axes[1:], ["tsflow", "tsflow_rollout3"]):
            p = root / dataset / method / "forecasts.npz"
            if (p.parent / "results.json").exists() and p.exists():
                forecast_panel(ax, np.load(p), title=f"{LABELS[method]} · одно и то же TEST-окно")
                ax.legend(fontsize=9)
            else:
                ax.text(.5, .5, f"{LABELS[method]}: обучение не завершено", ha="center", transform=ax.transAxes)
                ax.set_axis_off()
        fig.suptitle(f"{dataset} · TEST · фиксированная предыстория 240 · готово {len(group)}/10")
        out = destination / dataset
        out.mkdir(exist_ok=True)
        fig.savefig(out / "test_comparison.png", dpi=140)
        fig.savefig(out / "test_comparison.pdf")
        plt.close(fig)


if __name__ == "__main__":
    build_report()
