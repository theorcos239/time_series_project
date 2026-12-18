"""Цветные таблицы CRPS9 из сводки: PNG, PDF и CSV для презентации."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from settings import ROOT, DATASETS


def draw_table(frame, title, destination, profile, separators=()):
    values = frame.to_numpy(dtype=float)
    # Цвет показывает место внутри столбца, а не сопоставляет масштабы датасетов.
    ranks = frame.rank(axis=0, method="min", pct=True).to_numpy()
    cmap = LinearSegmentedColormap.from_list("table_ranks", ["#a4d8c5", "#f1f5f8", "#f3d9cc"])
    height = 2.8 + .46 * len(frame)
    fig, ax = plt.subplots(figsize=(13.5, height), facecolor="white")
    fig.subplots_adjust(left=.245, right=.985, bottom=.14, top=1 - 1.15 / height)
    ax.imshow(ranks, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(frame.columns)), frame.columns, fontsize=11)
    ax.set_yticks(range(len(frame)), frame.index, fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=12)
    ax.set_xticks(np.arange(-.5, len(frame.columns), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(frame), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for j in range(values.shape[1]):
        best = np.nanmin(values[:, j])
        for i in range(values.shape[0]):
            value = values[i, j]
            label = "—" if not np.isfinite(value) else f"{value:.3f}"
            ax.text(j, i, label, ha="center", va="center", color="#172b3a",
                    fontsize=11, fontweight="bold" if value == best else "normal")
    for y in separators:
        ax.axhline(y - .5, color="#718395", linewidth=1.5)
    fig.text(.04, 1 - .30 / height, title, fontsize=20, weight="bold", color="#172b3a", va="top")
    subtitle = ("SMOKE · 1 seed · 4 тестовых окна · нейросети: 1 эпоха / 2 батча"
                if profile == "smoke" else f"{profile.upper()} · средний CRPS9 по доступным seed")
    fig.text(.04, 1 - .69 / height, subtitle, fontsize=11, color="#536475", va="top")
    fig.text(.04, .075, "CRPS9 ↓   Меньше — лучше. Жирным — минимум в столбце (до округления).",
             fontsize=10, color="#33495b")
    fig.text(.04, .035, "Цвет — место внутри датасета: зелёный → лучше, персиковый → хуже."
             + ("   Короткие проверки, не качество статьи." if profile == "smoke" else ""),
             fontsize=10, color="#536475")
    fig.savefig(destination.with_suffix(".png"), dpi=180, facecolor="white")
    fig.savefig(destination.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    frame.to_csv(destination.with_suffix(".csv"), index_label="model")


def build_tables(summary_path=ROOT / "results/summary.csv"):
    data = pd.read_csv(summary_path, keep_default_na=False)
    for profile, group in data.groupby("profile"):
        tables = {name: {} for name in ["main", "ablation", "rollout"]}
        for row in group.to_dict("records"):
            mode, prior = row["mode"], row["prior"]
            lags, ema, bidirectional = [str(row[k]).lower() == "true"
                                        for k in ["lags", "ema", "bidirectional"]]
            rounds = int(row["rollout_rounds"])
            def put(table, label):
                tables[table].setdefault(label, {})[row["dataset"]] = float(row["mean"])
            if mode not in ["conditional", "unconditional"]:
                names = {"arima": "AutoARIMA", "ets": "AutoETS", "seasonal": "Seasonal naive",
                         "deepar": "DeepAR", "dlinear": "DLinear", "tft": "TFT",
                         "wavenet": "WaveNet", "patchtst": "PatchTST"}
                put("main", names[mode])
            elif rounds == 0 and ema and bidirectional and lags == (mode == "conditional"):
                put("main", f"TSFlow {'Cond' if mode == 'conditional' else 'Uncond'} · {prior.upper()}")
            if mode == "conditional" and prior == "ou":
                if lags and ema and bidirectional:
                    put("rollout", "Базовая модель" if rounds == 0 else f"Исправление: {rounds} шага" if rounds > 1 else "Исправление: 1 шаг")
                if rounds == 0:
                    label = ("Базовая модель" if lags and ema and bidirectional else
                             "Без лагов" if not lags else "Без EMA" if not ema else "Однонаправленная S4")
                    put("ablation", label)
        main_order = [f"TSFlow {mode} · {prior}" for mode in ["Cond", "Uncond"]
                      for prior in ["ISO", "OU", "SE", "PE"]]
        main_order += ["Seasonal naive", "AutoARIMA", "AutoETS", "DeepAR", "DLinear", "TFT", "WaveNet", "PatchTST"]
        orders = {"main": main_order,
                  "ablation": ["Базовая модель", "Без лагов", "Без EMA", "Однонаправленная S4"],
                  "rollout": ["Базовая модель", "Исправление: 1 шаг", "Исправление: 3 шага"]}
        titles = {"main": "Основные модели · CRPS9", "ablation": "Абляции TSFlow Conditional OU · CRPS9",
                  "rollout": "Обучение на исправленных траекториях · CRPS9"}
        destination = ROOT / "visualizations" / profile / "tables"
        destination.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            frame = pd.DataFrame.from_dict(rows, orient="index").reindex(
                index=orders[name], columns=list(DATASETS))
            if frame.isna().all().all():
                continue
            draw_table(frame, titles[name], destination / name, profile,
                       separators=[4, 8, 11] if name == "main" else [])
        print(f"Таблицы: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results/summary.csv")
    build_tables(parser.parse_args().summary)
