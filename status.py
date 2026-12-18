"""Показать, какие короткие прогоны завершены, и обновить сводку проверки."""
import json
from pathlib import Path

from settings import ROOT, DATASETS, PRIORS, SEEDS


def status():
    seed = SEEDS[0]
    groups = {"main": [], "ablation": [], "rollout": [], "baselines": []}
    methods = ["seasonal", "deepar", "dlinear", "tft", "wavenet", "patchtst", "arima", "ets"]
    for dataset in DATASETS:
        for mode in ["conditional", "unconditional"]:
            for prior in PRIORS:
                groups["main"].append(f"{dataset}_{mode}_{prior}_{seed}_base")
        for variant in ["base", "no_lags", "no_ema", "one_direction"]:
            groups["ablation"].append(f"{dataset}_conditional_ou_{seed}_{variant}")
        for variant in ["base", "rollout_1", "rollout_3"]:
            groups["rollout"].append(f"{dataset}_conditional_ou_{seed}_{variant}")
        groups["baselines"].extend(f"{dataset}_{method}_{seed}" for method in methods)
    report = {}
    for suite, names in groups.items():
        folders = [ROOT / "runs/smoke" / suite / name for name in names]
        missing = [p.name for p in folders if not (p / "results.json").exists()]
        report[suite] = {"completed": len(folders) - len(missing), "expected": len(folders), "missing": missing}
        print(f"{suite}: {len(folders) - len(missing)}/{len(folders)}")
        if suite == "main":
            report[suite]["steps_completed"] = sum((p / "steps.json").exists() for p in folders)
            report[suite]["generation_completed"] = sum((p / "generation.json").exists() for p in folders)
            report[suite]["prior_sampling_completed"] = sum((p / "prior_sampling.json").exists() for p in folders)
            print(f"  NFE-кривые: {report[suite]['steps_completed']}/64; генерация: {report[suite]['generation_completed']}/32")
            print(f"  prior sampling: {report[suite]['prior_sampling_completed']}/32")
    (ROOT / "results/status.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    status()
