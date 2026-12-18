"""Метрики считаются в исходном масштабе. CRPS9 — как mean_wQuantileLoss GluonTS."""
import numpy as np
from scipy.spatial.distance import cdist
import ot


def forecast_metrics(y, samples, observed=None):
    y = np.asarray(y, dtype=float)
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 3 or samples.shape[::2] != y.shape:
        raise ValueError("Ожидаются y=(N,H), samples=(N,S,H)")
    mask = np.isfinite(y) if observed is None else np.isfinite(y) & (observed > 0)
    if not mask.any() or not np.isfinite(samples).all():
        raise ValueError("Пустые наблюдения или нечисловой прогноз")
    denominator = np.abs(y[mask]).sum()
    if denominator <= 0:
        raise ValueError("Нормированные метрики не определены для нулевого ряда")
    quantiles = np.arange(0.1, 1, 0.1)
    # GluonTS SampleForecast использует ближайшую порядковую статистику.
    ordered = np.sort(samples, axis=1)
    indices = np.round((samples.shape[1] - 1) * quantiles).astype(int)
    forecasts = ordered[:, indices, :]
    residual = y[:, None, :] - forecasts
    pinball = np.maximum(quantiles[None, :, None] * residual,
                         (quantiles[None, :, None] - 1) * residual)
    crps9 = np.mean([2 * pinball[:, i][mask].sum() / denominator for i in range(9)])
    median = ordered[:, round((samples.shape[1] - 1) * 0.5), :]
    mean = samples.mean(axis=1)
    low, high = forecasts[:, 0], forecasts[:, -1]
    # Эмпирический CRPS без нормировки, O(S log S).
    n = samples.shape[1]
    weights = (2 * np.arange(1, n + 1) - n - 1)[None, :, None]
    crps = np.abs(samples - y[:, None, :]).mean(axis=1) - (ordered * weights).sum(axis=1) / n**2
    return {"CRPS9": float(crps9), "CRPS": float(crps[mask].mean()),
            "ND": float(np.abs(y - median)[mask].sum() / denominator),
            "NRMSE": float(np.sqrt(np.mean((y - mean)[mask]**2)) / np.mean(np.abs(y[mask]))),
            "coverage80": float(((y >= low) & (y <= high))[mask].mean()),
            "width80": float((high - low)[mask].mean())}


def wasserstein2(real, generated):
    """Точный эмпирический W2; 10000 x 10000 требует около 0.8 ГБ под costs."""
    costs = cdist(real, generated, metric="sqeuclidean")
    return float(np.sqrt(ot.emd2(ot.unif(len(real)), ot.unif(len(generated)),
                                costs, numItermax=10_000_000)))
