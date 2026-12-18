"""Создание сетки обучений и повторная оценка сохранённых моделей."""
import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import torch
from filelock import FileLock

from settings import ROOT, DATASETS, SEEDS, PRIORS, make_config
from train import write_json, load_run, evaluate, seed_everything, generation_experiment
from visualize import plot_run


def make_grid(args):
    folder = ROOT / "configs" / args.suite
    folder.mkdir(parents=True, exist_ok=True)
    seeds = [SEEDS[0]] if args.smoke else SEEDS
    modes = ["conditional", "unconditional"] if args.suite == "main" else ["conditional"]
    priors = PRIORS if args.suite == "main" else ["ou"]
    jobs = []
    for dataset in args.datasets:
        for mode in modes:
            for prior in priors:
                for seed in seeds:
                    config = make_config(dataset, mode, prior, seed, args.smoke, args.device)
                    variants = {"base": config}
                    if args.suite == "ablation":
                        for label, key in [("no_lags", "use_lags"), ("no_ema", "use_ema")]:
                            c = copy.deepcopy(config)
                            c["model"][key] = False
                            variants[label] = c
                        c = copy.deepcopy(config)
                        c["model"]["backbone_params"]["bidirectional"] = False
                        variants["one_direction"] = c
                    if args.suite == "rollout":
                        # Равное число optimizer updates, НЕ равное время обучения.
                        for rounds in [1, 3]:
                            c = copy.deepcopy(config)
                            c["rollout_rounds"] = rounds
                            variants[f"rollout_{rounds}"] = c
                    for label, c in variants.items():
                        name = f"{dataset}_{mode}_{prior}_{seed}_{label}"
                        path = folder / f"{c['profile']}_{name}.json"
                        write_json(path, c)
                        out = ROOT / "runs" / c["profile"] / args.suite / name
                        jobs.append([sys.executable, str(ROOT / "train.py"), "--config", str(path),
                                     "--out", str(out), "--resume"])
    write_json(folder / f"jobs_{'smoke' if args.smoke else 'paper'}.json", jobs)
    print(f"Подготовлено обучений: {len(jobs)}. Конфиги: {folder}", flush=True)
    if args.execute:
        for cmd in jobs:
            out = Path(cmd[cmd.index("--out") + 1])
            if (out / "results.json").exists():
                print(f"Готово ранее: {out.name}")
                continue
            subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    grid = sub.add_parser("grid")
    grid.add_argument("--suite", choices=["main", "ablation", "rollout"], default="main")
    grid.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    grid.add_argument("--device", default="cpu")
    grid.add_argument("--smoke", action="store_true")
    grid.add_argument("--execute", action="store_true")
    for name in ["steps", "generation", "prior-sampling"]:
        p = sub.add_parser(name)
        p.add_argument("folder", type=Path)
        p.add_argument("--device", default="cpu")
        p.add_argument("--steps", type=int, nargs="+", default=[4, 8, 16, 32])
        if name == "generation":
            p.add_argument("--count", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "grid":
        make_grid(args)
        return
    with FileLock(str(args.folder / "run.lock")):
        evaluate_action(args)


def evaluate_action(args):
    if args.action == "generation":
        generation_experiment(args.folder, args.device, args.count, args.steps)
        plot_run(args.folder)
    else:
        config, model, (_, val, test, _) = load_run(args.folder, args.device)
        original = json.loads((args.folder / "results.json").read_text())
        rows = []
        if args.action == "steps":
            for steps in args.steps:
                if steps < 1:
                    raise ValueError("Число шагов должно быть положительным")
                seed_everything(config["seed"] + 200000)
                rows.append(evaluate(model, test, config, steps=steps, guidance=original["guidance"]))
            write_json(args.folder / "steps.json", rows)
        else:
            if model.conditional:
                raise ValueError("Conditional prior sampling проверяется на unconditional-модели")
            for iterations in [0, 1, 2, 4, 8]:
                model.net.iterations = iterations
                seed_everything(config["seed"] + 200000)
                metrics = evaluate(model, test, config, guidance=original["guidance"])
                rows.append({"prior_iterations": iterations, **metrics})
            write_json(args.folder / "prior_sampling.json", rows)
        plot_run(args.folder)


if __name__ == "__main__":
    main()
