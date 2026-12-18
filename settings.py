"""Параметры из статьи и авторских конфигов. Smoke — только проверка запуска."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUTHOR_COMMIT = "ff893176a41a1037f63efae674aab71480eee7d0"
DATASETS = {
    "electricity": ("electricity_nips", "H", 24),
    "exchange": ("exchange_rate_nips", "B", 30),
    "kddcup": ("kdd_cup_2018_without_missing", "H", 48),
    "m4": ("m4_hourly", "H", 48),
    "solar": ("solar_nips", "H", 24),
    "traffic": ("traffic_nips", "H", 24),
    "uber": ("uber_tlc_hourly", "H", 24),
    "wiki": ("wiki2000_nips", "1D", 30),
}
SEEDS = [6432, 6433, 6434, 6435, 6436]
PRIORS = ["iso", "ou", "se", "pe"]


def comparison_config(dataset, rounds=0, device="cpu"):
    """Учебное обучение с общим бюджетом истории, отдельно от smoke/paper."""
    config = make_config(dataset, device=device)
    horizon = config["model"]["prediction_length"]
    config.update(profile="comparison", fixed_history=240, rollout_rounds=rounds,
                  validation_artifacts=True)
    config["model"].update(context_length=240, use_lags=False, normalization="mean")
    config["model"]["prior_params"]["context_freqs"] = 240 // horizon
    config["training"].update(epochs=50, batches=64, batch_size=16, val_every=1,
                              min_epochs=10, patience=8, min_delta=1e-4)
    config["evaluation"].update(batch_size=2, checkpoint_val_limit=128)
    return config


def make_config(dataset="electricity", mode="conditional", prior="ou", seed=6432,
                smoke=False, device="cpu"):
    name, freq, horizon = DATASETS[dataset]
    conditional = mode == "conditional"
    context = horizon if conditional else (336 if freq == "H" else 210)
    prior_context = (horizon if prior == "iso" else 7 * horizon) if conditional else context
    return {
        "dataset": dataset, "dataset_name": name, "mode": mode, "seed": seed,
        "profile": "smoke" if smoke else "paper", "device": device,
        "model": {
            "setting": "univariate", "target_dim": 1,
            "context_length": context, "prediction_length": horizon,
            "frequency": freq,
            "normalization": "mean" if dataset == "wiki" and conditional else "longmean",
            "use_lags": conditional, "use_ema": True,
            "num_steps": 2 if smoke else 32, "solver": "euler",
            "matching": "random" if conditional else "ot",
            "backbone_params": {
                "input_dim": 1, "output_dim": 1, "step_emb": 64,
                "num_residual_blocks": 3, "residual_block": "s4",
                "hidden_dim": 64, "dropout": 0.0,
                "init_skip": False, "feature_skip": True,
            },
            "prior_params": {"kernel": prior, "gamma": 1.,
                             "context_freqs": prior_context // horizon},
            "optimizer_params": {"lr": 1e-3, "weight_decay": 0.0},
            "ema_params": {"beta": 0.9999, "update_after_step": 128, "update_every": 1},
        },
        "training": {"epochs": 1 if smoke else (400 if conditional else 1000),
                     "batches": 2 if smoke else 128, "batch_size": 2 if smoke else 64,
                     "val_every": 1 if smoke else (20 if conditional else 50),
                     "clip": 0.5},
        "evaluation": {"samples": 4 if smoke else 100, "val_samples": 4 if smoke else 16,
                       "batch_size": 2 if smoke else 4,
                       "limit": 4 if smoke else None,
                       "generation_samples": 16 if smoke else 10000},
        "train_series_limit": 4 if smoke else None,
        "guidance_grid": [8] if smoke else [8, 16, 24, 32],
        "prior_iterations": 1 if smoke else 4,
        "rollout_rounds": 0,
    }
